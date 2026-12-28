import csv
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.training_metrics import TrainingMetrics


def record_round(rank, folder, world):
    recovery = SimpleNamespace(directory=folder / "recovery", rank=rank, world_size=world, step=0)
    opt = SimpleNamespace(param_groups=[dict(kind="muon", lr=0.02)],
                          inner_step_count=0, last_sync_step=0, H=2)
    metrics = TrainingMetrics(recovery, "cpu", 32)
    metrics.publish(0, opt, False, 3.5)
    for step in (1, 2):
        opt.inner_step_count = step
        metrics.add(torch.tensor(1.0 + rank), torch.tensor(1))
        metrics.add(torch.tensor(3.0 + rank), torch.tensor(3 if rank == 0 else 1))
        metrics.finish_step(step, opt, 1.0, 0.25)
        if step == 2:
            opt.last_sync_step = 2
        metrics.publish(step, opt, False, 2.5 if step == 2 else None)
        if rank == 0 and step == 1:
            assert len(metrics.pending) == 1


def distributed_round(rank, folder):
    store = dist.FileStore(str(folder / "store"), 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        record_round(rank, folder, 2)
    finally:
        dist.destroy_process_group()


def test_weighted_microbatches(tmp_path):
    record_round(0, tmp_path, 1)
    with (tmp_path / "metrics.csv").open() as stream:
        initial, first, last = csv.DictReader(stream)
    assert initial["val_bpb"] == "3.5" and not initial["loss_raw"]
    assert first["loss_raw"] == "2.5" and first["loss_std"] == "0.0"
    assert first["outer_sync"] == "0" and not first["val_bpb"]
    assert last["outer_sync"] == "1" and last["val_bpb"] == "2.5"
    assert last["time_s"] == "0.5" and last["loss_tokens"] == "8"


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_weighted_workers(tmp_path):
    mp.spawn(distributed_round, args=(tmp_path,), nprocs=2)
    with (tmp_path / "metrics.csv").open() as stream:
        _, first, last = csv.DictReader(stream)
    assert first["loss_rank_0"] == "2.5" and first["loss_rank_1"] == "3.0"
    assert first["loss_std"] == "0.25"
    assert float(first["loss_raw"]) == pytest.approx(16 / 6)
    assert float(last["loss_smooth"]) == pytest.approx(16 / 6)
    assert last["loss_tokens"] == "12"


def test_resume_inside_round_replaces_later_rows(tmp_path):
    recovery = SimpleNamespace(directory=tmp_path / "recovery", rank=0, world_size=1, step=0)
    opt = SimpleNamespace(param_groups=[dict(kind="muon", lr=0.02)], H=2)
    metrics = TrainingMetrics(recovery, "cpu", 8)
    metrics.publish(0, opt, False, 4.0)

    def advance(step, value):
        opt.inner_step_count = step
        opt.last_sync_step = step - step % 2
        metrics.add(torch.tensor(value), 8)
        metrics.finish_step(step, opt, 1.0, 0.5)
        if step == 3:
            torch.save(metrics.state_dict(), tmp_path / "state.pt")
        metrics.publish(step, opt, False, None)

    for step in range(1, 5):
        advance(step, 2.0 if step < 4 else 99.0)
    recovery.step = 3
    state = torch.load(tmp_path / "state.pt", map_location="cpu", weights_only=True)
    metrics = TrainingMetrics(recovery, "cpu", 8, state)
    opt.inner_step_count, opt.last_sync_step = 3, 2
    metrics.publish(3, opt, False, None)
    advance(4, 2.0)
    with (tmp_path / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in rows] == list(range(5))
    assert float(rows[-1]["loss_smooth"]) == pytest.approx(2.0)
    assert rows[-1]["loss_tokens"] == "32"
    assert rows[-1]["time_s"] == "2.0"
