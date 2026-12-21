"""CPU tests for ISO-C aggregation at nanochat's outer synchronization boundary."""

import copy
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.diloco import DiLoCoWrapper


def make_model(target, dtype=torch.float64):
    model = torch.nn.Linear(3, 2, dtype=dtype)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    wrapper = DiLoCoWrapper(
        [torch.optim.SGD(model.parameters(), lr=1.0)], model,
        H=2, outer_lr=1.0, outer_momentum=0.5,
        aggregation="isoloco", orthogonalize_object=target,
    )
    return model, wrapper


def local_step(model, wrapper, diagonal, bias):
    model.weight.grad = torch.zeros_like(model.weight)
    model.weight.grad.diagonal().copy_(model.weight.new_tensor(diagonal))
    model.bias.grad = torch.full_like(model.bias, bias)
    wrapper.step()
    wrapper.zero_grad()


def check_distributed(rank, world_size, store_path):
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        for target, expected in (("gradient", (1.0, -8.0)), ("update", (1.25, -7.25))):
            model, wrapper = make_model(target)
            # Local diagonals have different signs. Projecting before reduction
            # produces a different result than projecting the mean diag(3, 1).
            offset = 4 * (rank - (world_size - 1) / 2)
            local_step(model, wrapper, [3 + offset, 1 - offset], 1 + offset)
            local_step(model, wrapper, [0, 0], 0)
            local_step(model, wrapper, [-1 + offset, 5 - offset], 2 + offset)
            wrapper.sync_if_pending()
            wanted = torch.zeros_like(model.weight)
            wanted.diagonal().copy_(wanted.new_tensor(expected))
            torch.testing.assert_close(model.weight, wanted)
            torch.testing.assert_close(model.bias, torch.full_like(model.bias, -4.75))
    finally:
        dist.destroy_process_group()


class TestIsoLoCo(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_four_workers_match_hand_computed_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(check_distributed, args=(4, str(Path(tmp) / "store")), nprocs=4)

    def test_bfloat16_checkpoint_resume_during_local_round(self):
        for target in ("gradient", "update"):
            with self.subTest(target=target):
                model, wrapper = make_model(target, torch.bfloat16)
                local_step(model, wrapper, [3, 1], 1)
                local_step(model, wrapper, [0, 0], 0)
                local_step(model, wrapper, [-1, 5], 2)
                model2, wrapper2 = make_model(target, torch.bfloat16)
                model2.load_state_dict(model.state_dict())
                wrapper2.load_state_dict(copy.deepcopy(wrapper.state_dict()))
                wrapper.sync_if_pending()
                wrapper2.sync_if_pending()
                for a, b in zip(model.parameters(), model2.parameters()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                self.assertEqual(wrapper2.last_sync_step, 3)

    def test_resume_rejects_different_outer_update(self):
        model, wrapper = make_model("gradient")
        mean = DiLoCoWrapper([torch.optim.SGD(model.parameters(), lr=1)], model)
        with self.assertRaisesRegex(ValueError, "Checkpoint uses mean"):
            wrapper.load_state_dict(mean.state_dict())
        _, other = make_model("update")
        with self.assertRaisesRegex(ValueError, "isoloco/gradient"):
            other.load_state_dict(wrapper.state_dict())
