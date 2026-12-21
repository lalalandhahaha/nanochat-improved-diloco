"""Launch named nanochat experiments or fine-tune existing base checkpoints."""

# 中文使用说明见同目录 EXPERIMENTS.md。在训练服务器上，从下面三条命令开始：
# python exp.py list                     # 查看已有底模的标签
# python exp.py sft TAG1 TAG2 --dry-run   # 预览两个已有底模的 SFT，TAG 换成实际标签
# python exp.py isoloco --dry-run         # 预览 IsoLoCo 预训练和后续 SFT
# python exp.py llama-isoloco --smoke     # 实跑 3 步预训练和 2 步 SFT，另存短跑权重

import argparse
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from scripts.train_options import base_parser, sft_parser, validate_diloco_intervals

ROOT = Path(__file__).resolve().parent
METHODS = {
    "ddp": {"use-diloco": 0},
    "diloco": {"use-diloco": 1, "diloco-aggregation": "mean"},
    "isoloco": {"use-diloco": 1, "diloco-aggregation": "isoloco"},
}


def tag_name(tag):
    if not tag or tag in (".", "..") or any(c in tag for c in '/\\:*?"<>|'):
        raise ValueError(f"Invalid checkpoint tag: {tag!r}")
    return tag


def grid(options):
    keys = [key for key, value in options.items() if isinstance(value, list)]
    for key in keys:
        if not options[key]:
            raise ValueError(f"Empty sweep for {key}")
    for values in itertools.product(*(options[key] for key in keys)):
        variant = dict(zip(keys, values))
        label = "".join(f"-{key}-{value}" for key, value in variant.items())
        yield options | variant, label


def flags(options):
    args = []
    for key, value in options.items():
        if value is True:
            args.append(f"--{key}")
        elif value is not False:
            args.append(f"--{key}={value}")
    return args


def checked_options(common, custom, reserved):
    merged = common | custom
    if conflict := merged.keys() & reserved:
        raise ValueError(f"Launcher sets these options automatically: {sorted(conflict)}")
    return merged


def plan(args, config, workers):
    jobs = []
    destinations = set()
    suffix = ("-smoke" if args.smoke else "") + (f"-{args.suffix}" if args.suffix else "")
    base_cli, sft_cli = base_parser(), sft_parser()
    base_cli.allow_abbrev = sft_cli.allow_abbrev = False

    def add(stage, tag, options):
        destination = (stage, tag_name(tag))
        if destination in destinations:
            raise ValueError(f"Repeated {stage} output tag: {tag}")
        destinations.add(destination)
        options["run"] = "dummy" if args.smoke else f"{tag}-{stage}"
        if args.smoke:
            options["eval-every"] = -1
            if stage == "base":
                if options.get("resume-from-step", -1) >= 0:
                    raise ValueError("--smoke starts a fresh base model and cannot resume training")
                options.update({"num-iterations": 3, "warmup-steps": 1, "save-every": -1,
                                "core-metric-every": -1, "sample-every": -1, "eval-svd": -1})
                if options["use-diloco"]:
                    options["diloco-H"] = 2
            else:
                options.update({"num-iterations": 2, "chatcore-every": -1})
        argv = flags(options)
        parsed = (base_cli if stage == "base" else sft_cli).parse_args(argv)
        module = "scripts.base_train" if stage == "base" else "scripts.chat_sft"
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={workers}", "-m", module, *argv]
        jobs.append((stage, tag, command, parsed))
        return parsed

    def add_sft(source, output, options, step):
        for variant, label in grid(options):
            tag = output + label
            params = variant | {"model-tag": source, "output-tag": tag}
            if step is not None:
                params["model-step"] = step
            add("sft", tag, params)

    reserved = {"model-tag", "output-tag", "run", "model-step"}
    if args.names[0] == "sft":
        if len(args.names) < 2 or args.base_only:
            raise ValueError("Use: python exp.py sft BASE_TAG [BASE_TAG ...]")
        for source in args.names[1:]:
            tag_name(source)
            output = source + (f"-step{args.step}" if args.step is not None else "") + suffix
            add_sft(source, output, checked_options(config["sft"], {}, reserved), args.step)
        return jobs

    if args.step is not None:
        raise ValueError("--step selects a checkpoint for the sft command")
    for name in args.names:
        if name not in config["experiments"]:
            raise ValueError(f"Unknown experiment {name!r}. Available: {', '.join(config['experiments'])}")
        spec = config["experiments"][name]
        if extra := spec.keys() - {"method", "base", "sft"}:
            raise ValueError(f"Unknown fields in {name}: {sorted(extra)}")
        method = METHODS[spec["method"]]
        base = checked_options(config["base"], spec.get("base", {}), reserved | {"use-diloco", "diloco-aggregation"})
        sft = checked_options(config["sft"], spec.get("sft", {}), reserved)
        for variant, label in grid(base):
            prefix = name
            if variant.get("architecture") == "llama" and not name.startswith("llama-"):
                prefix = f"llama-{name}"
            tag = f"{prefix}-d{variant.get('depth', base_cli.get_default('depth'))}-{workers}gpu{label}{suffix}"
            parsed = add("base", tag, variant | method | {"model-tag": tag})
            micro_tokens = workers * parsed.device_batch_size * parsed.max_seq_len
            if micro_tokens <= 0 or (parsed.total_batch_size != -1 and
                                     (parsed.total_batch_size <= 0 or parsed.total_batch_size % micro_tokens)):
                raise ValueError(f"{tag}: total-batch-size must be divisible by tokens per micro-batch ({micro_tokens})")
            # Dynamic horizons and restored H are resolved inside base_train.
            if parsed.resume_from_step < 0:
                validate_diloco_intervals(parsed, parsed.diloco_H, parsed.num_iterations)
            if not args.base_only:
                add_sft(tag, tag, sft, parsed.num_iterations if parsed.num_iterations > 0 else None)
    return jobs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+", help="list, experiment names, or sft followed by existing base tags")
    cli.add_argument("--config", type=Path, default=ROOT / "runs/experiments.json")
    cli.add_argument("--devices", help="comma-separated GPU IDs (default: CUDA_VISIBLE_DEVICES or four GPUs)")
    cli.add_argument("--suffix", help="append a name to output tags, e.g. v2")
    cli.add_argument("--step", type=int, help="specific base checkpoint for SFT (default: latest)")
    cli.add_argument("--base-only", action="store_true")
    cli.add_argument("--smoke", action="store_true", help="short pipeline check with separate tags, 3 base steps (H=2), 2 SFT steps, no evaluation")
    cli.add_argument("--dry-run", action="store_true", help="print all commands without starting training")
    args = cli.parse_args()
    env = os.environ.copy()
    devices = args.devices if args.devices is not None else env.get("CUDA_VISIBLE_DEVICES")
    workers = 4
    if devices is not None:
        ids = [device.strip() for device in devices.split(",")]
        if any(not device or device == "-1" for device in ids) or len(set(ids)) != len(ids):
            cli.error("Expected a non-empty list of distinct GPU IDs")
        env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
        workers = len(ids)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        cache = Path(env.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache/nanochat")
        if not cache.is_absolute():
            cache = ROOT / cache
        if args.names == ["list"]:
            print("Experiments:", ", ".join(config["experiments"]))
            print(f"Base checkpoints in {cache / 'base_checkpoints'}:")
            for folder in sorted((cache / "base_checkpoints").glob("*/")):
                steps = [int(p.stem[6:]) for p in folder.glob("model_*.pt") if p.stem[6:].isdigit()]
                if steps:
                    print(f"  {folder.name}  (latest step {max(steps)})")
            return
        jobs = plan(args, config, workers)
        print(f"{len(jobs)} stages | {workers} GPU(s) | CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '(inherited default)')}")
        for stage, tag, command, opts in jobs:
            print(f"[{stage}] {tag}", flush=True)
            if args.dry_run:
                print(f"  {shlex.join(command)}", flush=True)
                continue
            folder = "base_checkpoints" if stage == "base" else "chatsft_checkpoints"
            resume = stage == "base" and opts.resume_from_step >= 0
            if not resume and any((cache / folder / tag).glob("model_*.pt")):
                raise ValueError(f"Output already exists: {folder}/{tag}. Use a new --suffix, "
                                 "or use the sft command to train from an existing base.")
            if args.names[0] == "sft":
                pattern = "model_[0-9]*.pt" if opts.model_step is None else f"model_{opts.model_step:06d}.pt"
                if not any(p for p in (cache / "base_checkpoints" / opts.model_tag).glob(pattern)
                           if p.stem.removeprefix("model_").isdigit()):
                    raise ValueError(f"No matching base checkpoint for {opts.model_tag} in {cache}")
        if not args.dry_run:
            for stage, tag, command, _ in jobs:
                print(f"Starting {stage}: {tag}", flush=True)
                subprocess.run(command, cwd=ROOT, env=env, check=True)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        cli.error(str(exc))
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
