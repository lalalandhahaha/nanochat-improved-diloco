"""Regression checks for the managed experiment queue and rolling snapshots."""
import csv
import json
import runpy
import shlex
import sys
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from experiments import run
from nanochat.recovery import complete_steps
from tasks.common import load_hub_dataset


@pytest.mark.parametrize("smoke", [True, False])
def test_torchrun_forwards_run_name(tmp_path, capsys, smoke):
    from torch.distributed.run import get_args_parser

    config = yaml.safe_load(run.CONFIG.read_text(encoding="utf-8"))
    gpus, plans = run.plan_experiments(config, None, smoke)
    run.run_queue(tmp_path, plans, gpus, smoke, True)
    parser = get_args_parser()
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()
                if "torch.distributed.run" in line]
    assert len(commands) == 22
    for command in commands:
        args = parser.parse_args(command[3:])
        assert args.module and args.training_script.startswith("scripts.")
        assert args.training_script_args[0].startswith("--run=")


@pytest.mark.parametrize("smoke", [True, False])
def test_ddp_baseline_only_uses_ddp_sft(tmp_path, smoke):
    config = yaml.safe_load(run.CONFIG.read_text(encoding="utf-8"))
    gpus, plans = run.plan_experiments(config, None, smoke)
    rows, queue = run.build_queue(plans, tmp_path, gpus, smoke)
    assert len(queue) == 22
    assert len(rows) == 7
    for mode in ("both", "diloco", "ddp"):
        config["chat_sft"]["mode"] = mode
        gpus, plans = run.plan_experiments(config, "ddp", smoke)
        rows, queue = run.build_queue(plans, tmp_path, gpus, smoke)
        assert [row["sft_mode"] for row in rows] == ["ddp"]
        assert [stage[0] for stage in queue] == ["base_train", "base_eval", "chat_sft", "chat_eval"]
        assert "--use-diloco=0" in queue[0][-1]
        assert "--matrix-optimizer=muon" in queue[0][-1]
        assert "--mode=ddp" in queue[2][-1]
        assert not any(flag.startswith("--diloco-") for stage in queue for flag in stage[-1])


def test_resume_second_branch_and_keep_other_rows(tmp_path, monkeypatch):
    config = yaml.safe_load(run.CONFIG.read_text(encoding="utf-8"))
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    calls = []
    interrupt = True

    def launch(command, log, tag, report):
        nonlocal interrupt
        stage = log.stem
        calls.append(stage)
        flags = dict(item[2:].split("=", 1) for item in command if item.startswith("--") and "=" in item)
        if stage in ("base_train", "chat_sft"):
            if stage == "chat_sft":
                assert flags["output-tag"] == tag
                assert tag.startswith(flags["model-tag"] + "-" + flags["mode"])
                if flags["mode"] == "diloco" and "soap" in tag and flags["diloco-outer-lr"] == "0.75":
                    directory = log.parent / "recovery"
                    if interrupt:
                        interrupt = False
                        (directory / "1-0.pt").write_bytes(b"ok")
                        (directory / "step-000000000001.json").write_text("[2]")
                        (directory / "2-0.tmp").write_bytes(b"incomplete")
                        raise RuntimeError("interrupted")
                    assert flags["recovery-step"] == "1"
            root = "base_checkpoints" if stage == "base_train" else "chatsft_checkpoints"
            folder = tmp_path / root / tag
            folder.mkdir(parents=True, exist_ok=True)
            step = int(flags["num-iterations"])
            (folder / f"model_{step:06d}.pt").write_bytes(b"ok")
            (folder / f"meta_{step:06d}.json").write_text(json.dumps({"step": step}))
        else:
            assert flags["model-tag"] == tag
            fields = run.BASE_SCORES if stage == "base_eval" else run.CHAT_SCORES
            (log.parent / f"{stage}.json").write_text(json.dumps(dict.fromkeys(fields, 0.25)))

    monkeypatch.setattr(run, "run_stage", launch)

    def submit(selected=None):
        gpus, plans = run.plan_experiments(config, selected, True)
        run.run_queue(tmp_path, plans, gpus, True, False)

    with pytest.raises(RuntimeError, match="interrupted"):
        submit()
    assert calls == ["base_train", "base_eval", "chat_sft", "chat_eval", "chat_sft"]
    calls.clear()
    submit()
    assert calls[:2] == ["chat_sft", "chat_eval"]
    assert len(calls) == 18
    assert not list(tmp_path.rglob("recovery/*.pt"))
    calls.clear()
    submit("soap")
    assert not calls
    for filename in ("results.csv", "progress.csv"):
        with (tmp_path / filename).open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 7
        assert all(row["chat_eval" if filename == "progress.csv" else "status"] == "completed" for row in rows)
    # If only the final evaluation is incomplete, both trained models are reusable.
    next(tmp_path.glob("*soap*/*-ddp-*/chat_eval.json")).write_text("{")
    submit("soap")
    assert calls == ["chat_eval"]
    calls.clear()
    config["chat_sft"]["diloco-outer-lr"] = 0.5
    submit("soap")
    assert calls == ["chat_sft", "chat_eval"]


def test_concurrent_submission(tmp_path, monkeypatch):
    config = tmp_path / "experiments" / "config.yaml"
    config.parent.mkdir()
    config.write_text(run.CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(run, "CONFIG", config)
    monkeypatch.setattr(sys, "argv", ["run", "--smoke"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(run, "configure_wandb", Mock())
    monkeypatch.setattr(run, "configure_task_data", Mock())
    batch = tmp_path / "results" / "smoke" / "main"
    batch.mkdir(parents=True)
    with run.FileLock(batch / "run.lock"), pytest.raises(SystemExit, match="Another job"):
        run.main()
    assert not (batch / "results.csv").exists()


def test_partial_snapshot_and_offline_dataset(tmp_path, monkeypatch):
    (tmp_path / "step-000000000005.json").write_text("[2, 2]")
    (tmp_path / "5-0.pt").write_bytes(b"ok")
    assert not list(complete_steps(tmp_path, 2))
    (tmp_path / "5-1.pt").write_bytes(b"x")
    assert not list(complete_steps(tmp_path, 2))
    (tmp_path / "5-1.pt").write_bytes(b"ok")
    assert list(complete_steps(tmp_path, 2)) == [5]
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("NANOCHAT_OFFLINE_TASKS", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    folder = tmp_path / "task_data" / "example--tiny" / "default" / "train"
    folder.mkdir(parents=True)
    pq.write_table(pa.table({"text": ["local"]}), folder / "00000.parquet")
    (folder / "manifest.json").write_text('["00000.parquet"]')
    with patch("urllib.request.urlopen", side_effect=AssertionError("network access")):
        assert load_hub_dataset("example/tiny")[0]["text"] == "local"
        repo = tmp_path / "hub" / "datasets--example--tiny"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("v1")
        snapshot = repo / "snapshots" / "v1" / "all"
        snapshot.mkdir(parents=True)
        pq.write_table(pa.table({"text": ["offline"]}), snapshot / "validation-00000-of-00001.parquet")
        assert load_hub_dataset("example/tiny", "all", "validation")[0]["text"] == "offline"
        with pytest.raises(FileNotFoundError, match="example/tiny"):
            load_hub_dataset("example/tiny", split="test")


@pytest.mark.parametrize("optimizer,use_diloco", [("muon", 1), ("soap", 1), ("splus", 1), ("muon", 0)])
def test_cpu_training_resume(tmp_path, monkeypatch, optimizer, use_diloco):
    """Run real training loops with tiny local batches, including a partial DiLoCo round."""
    from nanochat import optim, dataloader
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    for name in ("adamw_step_fused", "muon_step_fused"):
        kernel = getattr(optim, name)
        monkeypatch.setattr(optim, name, getattr(kernel, "__wrapped__", kernel))
    parquet = tmp_path / "tiny.parquet"
    pq.write_table(pa.table({"text": [str(i % 100) for i in range(300)]}), parquet, row_group_size=150)
    monkeypatch.setattr(dataloader, "list_parquet_files", lambda **kwargs: [parquet, parquet])
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    monkeypatch.setattr(dataloader, loader.__name__, lambda *a, **kw: loader(
        *a, **kw, buffer_size=5, tokenizer_batch_size=4))
    tokenizer = Mock()
    tokenizer.get_vocab_size.return_value = 128
    tokenizer.get_bos_token_id.return_value = 0
    tokenizer.encode.side_effect = lambda batch, **kw: [[0, int(i), 1, 2] for i in batch]
    tokenizer.render_conversation.side_effect = lambda i: ([0, i, 2, 3], [0, 0, 1, 1])
    stubs = {
        "wandb": Mock(), "nanochat.tokenizer": Mock(get_tokenizer=lambda: tokenizer),
        "scripts.base_eval": Mock(), "scripts.chat_eval": Mock(),
        "tasks.common": Mock(TaskMixture=lambda tasks: list(range(32))),
        "tasks.smoltalk": Mock(), "tasks.mmlu": Mock(), "tasks.gsm8k": Mock(),
    }

    def compare(left, right):
        if isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                compare(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            for a, b in zip(left, right, strict=True):
                compare(a, b)
        elif torch.is_tensor(left):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right

    def train(module, flags):
        folder = tmp_path / (module + flags[0].split("=")[1]) / "recovery"
        def history():
            with (folder.parent / "metrics.csv").open() as stream:
                return list(csv.DictReader(stream))
        args = [module, "--device-type=cpu", "--model-tag=tiny", "--device-batch-size=2",
                "--eval-every=-1", "--save-every=1", f"--recovery-dir={folder}", *flags]
        with patch.object(sys, "argv", args):
            full = runpy.run_module(module, run_name="__main__")
        assert list(complete_steps(folder, 1)) == [full["step"] - 1]
        assert len(list(folder.glob("*.pt"))) == 1
        original = history()
        assert [int(r["step"]) for r in original] == list(range(1, full["step"] + 1))
        assert int(original[-1]["tokens"]) == 32 * full["step"]
        if module == "scripts.chat_sft":
            assert int(original[-1]["loss_tokens"]) == full["token_count"]
        if hasattr(full["optimizer"], "last_sync_step"):
            assert original[-1]["outer_sync"] == "1"
        with patch.object(sys, "argv", args + [f"--recovery-step={full['step'] - 1}"]):
            resumed = runpy.run_module(module, run_name="__main__")
        assert resumed["step"] == full["step"]
        def without_time(rows):
            return [{k: v for k, v in r.items() if k not in ("time_s", "wall_time_s")} for r in rows]
        assert without_time(history()) == without_time(original)
        for key in ("x", "y", "orig_model", "optimizer"):
            left, right = full[key], resumed[key]
            if hasattr(left, "state_dict"):
                left, right = left.state_dict(), right.state_dict()
            compare(left, right)
        if module == "scripts.chat_sft":
            assert full["token_count"] == resumed["token_count"]
        if hasattr(resumed["optimizer"], "last_sync_step"):
            assert resumed["optimizer"].last_sync_step == full["step"]

    with patch.dict(sys.modules, stubs), patch("torch.compile", lambda model, **kw: model), \
            patch("nanochat.common.DummyWandb"), patch("gc.freeze"), patch("gc.disable"):
        train("scripts.base_train", [
            "--depth=2", "--aspect-ratio=16", "--head-dim=16", "--window-pattern=L",
            "--num-iterations=4", "--total-batch-size=32", "--max-seq-len=8",
            "--diloco-H=2", f"--use-diloco={use_diloco}", "--core-metric-every=-1", "--sample-every=-1",
            f"--matrix-optimizer={optimizer}", "--precond-freq=2", "--precond-max-dim=32",
        ])
        modes = ("ddp", "diloco") if use_diloco else ("ddp",)
        for mode in modes:
            train("scripts.chat_sft", [f"--mode={mode}", "--diloco-H=3", "--chatcore-every=-1",
                                      f"--output-tag={mode}", "--model-step=4", "--matrix-lr=0.02"])
