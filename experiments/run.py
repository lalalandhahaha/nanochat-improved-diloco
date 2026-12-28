"""Run experiments/config.yaml in order and publish resumable results for each run_id."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import netrc
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from urllib.parse import urlsplit

import yaml
from filelock import FileLock, Timeout

from nanochat.matrix_options import resolve_matrix_options
from nanochat.recovery import complete_steps, prune_snapshots
from scripts.train_options import base_parser, sft_parser, validate_diloco_intervals, validate_sft_intervals


CONFIG = Path(__file__).with_name("config.yaml")
BASE_SCORES = ["train_bpb", "val_bpb", "CORE"]
CHAT_SCORES = [
    "sft_step", "sft_val_bpb", "ARC-Easy_pct", "ARC-Challenge_pct",
    "MMLU_pct", "GSM8K_pct", "HumanEval_pct", "ChatCORE",
]
COLUMNS = ["experiment", "optimizer", "matrix_lr", "sft_mode", "status", "base_tag",
           *BASE_SCORES, *CHAT_SCORES, "model_tag"]


def options(values):
    return [f"--{key}={value}" for key, value in values.items()]


def plan_experiments(config, selected, smoke):
    """Check the entire queue before spending GPU time on the first run."""
    gpus = 1 if smoke else config["gpus"]
    if type(gpus) is not int or gpus < 1:
        raise ValueError("gpus must be a positive integer")
    plans = {}
    for experiment in config["experiments"]:
        name = experiment["name"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name in plans:
            raise ValueError(f"Invalid or duplicate experiment name: {name}")
        if selected and name != selected:
            continue
        overrides = {key: value for key, value in experiment.items() if key != "name"}
        base = {**config["base_train"], **overrides}
        configured_mode = config["chat_sft"].get("mode", "ddp")
        if configured_mode not in ("ddp", "diloco", "both"):
            raise ValueError("chat_sft.mode must be ddp, diloco or both")
        sft = {key: value for key, value in config["chat_sft"].items()
               if key != "mode"}
        reserved = {"model-tag", "output-tag", "model-step", "run", "resume-from-step",
                    "recovery-dir", "recovery-step", "load-optimizer", "target-flops", "target-param-data-ratio", "device-type"}
        conflicts = reserved.intersection(base.keys() | sft.keys())
        if conflicts:
            raise ValueError(f"Launcher controls these options: {sorted(conflicts)}")
        if smoke:
            base.update({
                "depth": 4, "device-batch-size": 1, "total-batch-size": 2048,
                "max-seq-len": 2048, "num-iterations": 4, "diloco-H": 2,
                "warmup-steps": 1, "eval-every": -1, "core-metric-every": -1,
                "sample-every": -1, "save-every": 2,
            })
            if base.get("matrix-optimizer", "muon") != "muon":
                base["precond-freq"] = 2
            sft.update({"num-iterations": 2, "diloco-H": 2, "save-every": 1, "eval-every": 2, "eval-tokens": 4096, "chatcore-every": -1,
                        "device-batch-size": 1, "total-batch-size": 2048, "max-seq-len": 2048})
        sft.setdefault("device-batch-size", base["device-batch-size"])
        args = base_parser().parse_args(options(base))
        if args.use_diloco:
            sft_modes = ["ddp", "diloco"] if configured_mode == "both" else [configured_mode]
        else:
            sft_modes = ["ddp"]
            base = {key: value for key, value in base.items() if not key.startswith("diloco-")}
        sft_args = sft_parser().parse_args(options(sft))
        if "diloco" in sft_modes:
            validate_sft_intervals(sft_args)
        lr, _, _ = resolve_matrix_options(args.matrix_optimizer, args.use_diloco, args.matrix_lr,
                                          args.precond_freq, args.precond_solver, args.precond_max_dim)
        base["matrix-optimizer"] = args.matrix_optimizer
        base["matrix-lr"] = lr
        validate_diloco_intervals(args, args.diloco_H, args.num_iterations)
        if args.num_iterations < 1:
            raise ValueError(f"{name}: set a positive base_train num-iterations")
        for stage, params in [("base_train", args), ("chat_sft", sft_args)]:
            length = params.max_seq_len if params.max_seq_len is not None else args.max_seq_len
            total = params.total_batch_size if params.total_batch_size is not None else args.total_batch_size
            micro = gpus * params.device_batch_size * length
            if min(params.device_batch_size, length, total) <= 0 or total % micro:
                raise ValueError(f"{name}/{stage}: total-batch-size must be a positive multiple of {micro}")
        plans[name] = (base, sft, sft_modes)
    if not plans:
        raise ValueError(f"No matching experiments in {CONFIG}: {selected or 'empty queue'}")
    return gpus, plans


def configure_wandb(mode):
    if mode not in ("auto", "online", "offline", "disabled"):
        raise ValueError("wandb must be auto, online, offline or disabled")
    if mode == "auto":
        host = urlsplit(os.getenv("WANDB_BASE_URL", "https://api.wandb.ai")).hostname
        try:
            credentials = netrc.netrc(os.getenv("NETRC")).authenticators(host)
        except (OSError, netrc.NetrcParseError):
            credentials = None
        logged_in = os.getenv("WANDB_API_KEY") or (credentials and credentials[2])
        mode = os.getenv("WANDB_MODE") or ("online" if logged_in else "offline")
    os.environ["WANDB_MODE"] = mode
    project = os.environ.setdefault("WANDB_PROJECT", "nanochat-improved-diloco")
    print(f"W&B: {mode} | project: {project}")


def configure_task_data(config):
    if config.get("offline_tasks", False):
        os.environ["NANOCHAT_OFFLINE_TASKS"] = "1"
        print("Task datasets: offline, using local cache")


def run_stage(command, log_path, tag, progress):
    env = dict(os.environ, WANDB_RUN_GROUP=tag)
    env.setdefault("WANDB_DIR", str(log_path.parent))
    with log_path.open("ab") as log:
        log.write(("\n" + shlex.join(command) + "\n").encode())
        tail = b""
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            while chunk := process.stdout.read1(65536):
                log.write(chunk)
                log.flush()
                sys.stdout.buffer.write(chunk)
                lines = (tail + chunk).split(b"\n")
                tail = lines.pop()[-512:]
                for line in lines:
                    match = re.search(rb"step (\d+)(?:/\d+)? \(([\d.]+)%\) \| loss:", line)
                    if match:
                        progress(int(match[1]), match[2].decode())
            if process.wait():
                raise SystemExit(f"Stage failed (exit {process.returncode}). See {log_path}")


def save_summary(path, rows, columns):
    # Readers see either the previous complete CSV or the new complete CSV.
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


PROGRESS = ["experiment", "sft_mode", "base_train", "base_eval", "chat_sft", "chat_eval", "updated"]


def fingerprint(settings):
    encoded = json.dumps(settings, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


def build_queue(plans, batch_dir, gpus, smoke):
    """Each group starts with one base model shared by all its SFT branches."""
    rows, queue = [], []
    for name, (base, sft, modes) in plans.items():
        identity = [str(batch_dir), gpus, smoke, os.getenv("NANOCHAT_DTYPE"), base]
        base_tag = f"d{base['depth']}-{gpus}gpu-{name}-{fingerprint(identity)}"
        folder = batch_dir / base_tag
        step = base["num-iterations"]
        batch = base["device-batch-size"]
        base_flags = [f"--model-tag={base_tag}", "--device-type=cuda"]
        group = []
        queue.append(("base_train", base_tag, folder, group, base_flags + options(base)
                      + ["--target-flops=-1", "--target-param-data-ratio=-1"]))
        evaluation = base_flags + [f"--step={step}", "--eval=core,bpb,sample",
                                   f"--device-batch-size={batch}", f"--output-dir={folder}"]
        if smoke:
            evaluation += ["--max-per-task=2", "--split-tokens=4096"]
        queue.append(("base_eval", base_tag, folder, group, evaluation))
        for mode in modes:
            settings = {**sft, "mode": mode}
            if mode == "ddp":
                settings = {key: value for key, value in settings.items() if not key.startswith("diloco-")}
            tag = f"{base_tag}-{mode}-{fingerprint(settings)}"
            branch = folder / tag
            row = dict(experiment=name, optimizer=base["matrix-optimizer"], matrix_lr=base["matrix-lr"],
                       sft_mode=mode, base_tag=base_tag, model_tag=tag, status="pending",
                       base_train="pending", base_eval="pending", chat_sft="pending", chat_eval="pending")
            group.append(row)
            rows.append(row)
            training = base_flags + options(settings) + [
                f"--output-tag={tag}", f"--model-step={step}", "--load-optimizer=0",
            ]
            queue.append(("chat_sft", tag, branch, [row], training))
            evaluation = [f"--model-tag={tag}", "--source=sft", "--device-type=cuda", f"--batch-size={batch}"]
            if smoke:
                evaluation += ["--max-problems=2", "--max-new-tokens=32"]
            queue.append(("chat_eval", tag, branch, [row], evaluation))
    return rows, queue


def model_record(cache, stage, tag, step=None):
    root = "base_checkpoints" if stage == "base_train" else "chatsft_checkpoints"
    folder = cache / root / tag
    if step is None:
        # Managed training writes only one inference model per tag.
        path, = folder.glob("model_*.pt")
        step = int(path.stem.split("_")[1])
    path = folder / f"model_{step:06d}.pt"
    meta = json.loads((folder / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
    stat = path.stat()
    if meta["step"] != step or not stat.st_size:
        raise ValueError(f"Incomplete model: {path}")
    return {"step": step, "size": stat.st_size, "modified": stat.st_mtime_ns}


def read_scores(path, stage):
    values = json.loads(path.read_text(encoding="utf-8"))
    keys = BASE_SCORES if stage == "base_eval" else CHAT_SCORES
    return {key: values[key] for key in keys}


def restore_summary(summary, progress, rows):
    """Preserve other experiments and the last published state of queued branches."""
    if not summary.is_file():
        return
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        previous = {(r["experiment"], r["sft_mode"]): r for r in csv.DictReader(stream)}
    if progress.is_file():
        with progress.open(encoding="utf-8-sig", newline="") as stream:
            for record in csv.DictReader(stream):
                key = record["experiment"], record["sft_mode"]
                if key in previous:
                    previous[key].update(record)
    for row in rows:
        key = row["experiment"], row["sft_mode"]
        prior = previous.get(key)
        if prior and prior["model_tag"] == row["model_tag"]:
            row.update(prior)
        previous[key] = row
    rows[:] = previous.values()


def run_queue(batch_dir, plans, gpus, smoke, dry_run):
    rows, queue = build_queue(plans, batch_dir, gpus, smoke)
    cache = Path(os.getenv("NANOCHAT_BASE_DIR") or Path.home() / ".cache" / "nanochat")
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"]
    summary = batch_dir / "results.csv"
    progress = batch_dir / "progress.csv"
    records = {}
    if not dry_run:
        restore_summary(summary, progress, rows)

    def publish():
        save_summary(summary, rows, COLUMNS)
        save_summary(progress, rows, PROGRESS)

    for index, (stage, tag, folder, affected, flags) in enumerate(queue, 1):
        training = stage in ("base_train", "chat_sft")
        marker = folder / f"{stage}.done"
        metrics = folder / f"{stage}.json"
        recovery = folder / "recovery"
        prefix = f"[{index}/{len(queue)}] {tag} | {stage}"
        if training:
            flags.append(f"--recovery-dir={recovery}")
        else:
            flags.append(f"--metrics-file={metrics}")
        if dry_run:
            print(prefix)
            print(shlex.join(launcher + ["-m", f"scripts.{stage}", "--", f"--run={tag}-{stage}", *flags]))
            continue

        folder.mkdir(parents=True, exist_ok=True)
        parent = affected[0]["base_tag"] if stage == "chat_sft" else tag
        dependency = None if stage == "base_train" else records[parent]
        done = False
        if marker.exists():
            try:
                saved = json.loads(marker.read_text(encoding="utf-8"))
                if saved["parent"] == dependency:
                    if training:
                        model = model_record(cache, stage, tag, saved["model"]["step"])
                        done = model == saved["model"]
                    else:
                        scores = read_scores(metrics, stage)
                        done = scores == saved["scores"]
            except (ValueError, KeyError, OSError, TypeError):
                pass

        def update(status, detail):
            for row in affected:
                row["status"] = status
                row[stage] = detail
                row["updated"] = datetime.now().isoformat(timespec="seconds")
            publish()

        if done:
            print(prefix, "already completed")
        else:
            # Invalidate dependent cells before publishing the next attempt.
            for row in affected:
                if stage in ("base_train", "base_eval"):
                    for key in BASE_SCORES:
                        row.pop(key, None)
                    row["base_eval"] = "pending"
                if stage in ("base_train", "chat_sft", "chat_eval"):
                    for key in CHAT_SCORES:
                        row.pop(key, None)
                    row["chat_eval"] = "pending"
                    if training:
                        row["chat_sft"] = "pending"
            marker.unlink(missing_ok=True)
            if training:
                # A changed parent model invalidates any partial SFT work.
                signature = recovery / "parent.json"
                recovery.mkdir(exist_ok=True)
                expected = json.dumps(dependency, sort_keys=True)
                if not signature.exists() or signature.read_text() != expected:
                    prune_snapshots(recovery, gpus)
                    signature.write_text(expected)
                step = next(complete_steps(recovery, gpus), 0)
                prune_snapshots(recovery, gpus, keep=step)
                if step:
                    flags.append(f"--recovery-step={step}")
                    print(prefix, f"resuming at step {step}")
            else:
                metrics.unlink(missing_ok=True)
                if stage == "chat_eval":
                    flags.append(f"--step={dependency['step']}")
            print(prefix, "running")
            update(stage, "running")
            command = launcher + ["-m", f"scripts.{stage}", "--", f"--run={tag}-{stage}", *flags]

            def report(step, percent):
                if step % 10 == 0 or step < 3:
                    update(stage, f"step {step} ({percent}%)")

            try:
                run_stage(command, folder / f"{stage}.log", tag, report)
                saved = {"parent": dependency}
                if training:
                    model = model_record(cache, stage, tag)
                    saved["model"] = model
                else:
                    scores = read_scores(metrics, stage)
                    saved["scores"] = scores
                temporary = marker.with_suffix(".tmp")
                temporary.write_text(json.dumps(saved), encoding="utf-8")
                temporary.replace(marker)
            except (Exception, SystemExit, KeyboardInterrupt):
                update(f"failed: {stage}", "failed")
                raise
        if training:
            records[tag] = model
            prune_snapshots(recovery, gpus)
        else:
            for row in affected:
                row.update(scores)
        for row in affected:
            row[stage] = "completed"
            if stage == "chat_eval":
                row["status"] = "completed"
            elif not done:
                row["status"] = "pending"
            if not done or not row.get("updated"):
                row["updated"] = datetime.now().isoformat(timespec="seconds")
        publish()
    if not dry_run:
        print(f"Completed {sum(len(modes) for _, _, modes in plans.values())} results. Results: {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", help="Run only this experiment name")
    parser.add_argument("--smoke", action="store_true", help="Use tiny one-GPU settings")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without starting PyTorch")
    args = parser.parse_args()
    config_text = CONFIG.read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)
    gpus, plans = plan_experiments(config, args.name, args.smoke)
    print(f"{gpus} GPU(s) | {' -> '.join(plans)}")
    run_id = str(config.get("run_id", "main"))
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
        parser.error("Invalid run_id")
    batch_dir = CONFIG.parent.parent / "results" / ("smoke" if args.smoke else "full") / run_id
    if args.dry_run:
        return run_queue(batch_dir, plans, gpus, args.smoke, True)

    import torch

    visible = torch.cuda.device_count()
    print(f"Python: {sys.executable} | PyTorch: {torch.__version__} | CUDA GPUs visible: {visible}")
    if visible < gpus:
        raise SystemExit(f"Need {gpus} GPUs. Check the Slurm allocation.")
    configure_wandb(config["wandb"])
    configure_task_data(config)
    batch_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results and progress: {batch_dir}")
    try:
        with FileLock(batch_dir / "run.lock", timeout=0):
            (batch_dir / CONFIG.name).write_text(config_text, encoding="utf-8")
            run_queue(batch_dir, plans, gpus, args.smoke, False)
    except Timeout:
        raise SystemExit(f"Another job is running in {batch_dir}")


if __name__ == "__main__":
    main()
