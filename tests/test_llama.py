"""CPU checks for the LLaMA pretraining, checkpoint and SFT interfaces."""
import io
import itertools
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from exp import plan


class TestLlama(unittest.TestCase):
    def test_training_scripts_with_synthetic_data(self):
        """Run the actual scripts in order, replacing downloads, logging and compilation."""
        tokenizer = Mock()
        tokenizer.get_vocab_size.return_value = 128
        tokenizer.get_bos_token_id.return_value = 0
        tokenizer.render_conversation.return_value = ([0, 1, 2, 3], [0, 0, 1, 1])
        ids = torch.arange(16).view(2, 8)
        data = (ids, ids + 1, {"epoch": 1, "pq_idx": 0, "rg_idx": 0})
        stubs = {
            "wandb": Mock(),
            "nanochat.tokenizer": Mock(get_tokenizer=lambda: tokenizer),
            "nanochat.dataloader": Mock(tokenizing_distributed_data_loader_with_state_bos_bestfit=
                                        lambda *a, **kw: itertools.repeat(data)),
            "scripts.base_eval": Mock(), "scripts.chat_eval": Mock(),
            "tasks.common": Mock(TaskMixture=lambda tasks: [None] * 128),
            "tasks.smoltalk": Mock(), "tasks.mmlu": Mock(), "tasks.gsm8k": Mock(),
        }
        config = {
            "base": {"architecture": "llama", "device-type": "cpu", "depth": 2,
                     "aspect-ratio": 32, "head-dim": 32, "intermediate-size": 128,
                     "device-batch-size": 2, "max-seq-len": 8, "total-batch-size": 32},
            "sft": {"device-type": "cpu", "device-batch-size": 2},
            "experiments": {"tiny": {"method": "isoloco"}},
        }
        args = SimpleNamespace(names=["tiny"], suffix=None, step=None, base_only=False, smoke=True)
        jobs = plan(args, config, workers=1)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NANOCHAT_BASE_DIR=tmp), \
                patch.dict(sys.modules, stubs), patch("torch.compile", lambda model, **kw: model), \
                patch("nanochat.common.DummyWandb"), patch("gc.freeze"), patch("gc.disable"), \
                redirect_stdout(io.StringIO()):
            for stage, tag, command, _ in jobs:
                module = "scripts.base_train" if stage == "base" else "scripts.chat_sft"
                with patch.object(sys, "argv", command[command.index(module):]):
                    state = runpy.run_module(module, run_name="__main__")
                if stage == "base":
                    self.assertEqual(state["D_REF"], state["target_tokens"])
                    self.assertEqual(state["optimizer"].last_sync_step, 3)
                    self.assertEqual(state["model_config"].window_pattern, "L")
                else:
                    self.assertTrue(state["meta"]["diloco_sync_before_checkpoint"])
                    self.assertEqual(state["step"], 2)
            folder = Path(tmp) / "chatsft_checkpoints" / tag
            model, _, meta = build_model(folder, 2, torch.device("cpu"), "eval")
            self.assertEqual(model.config.architecture, "llama")
            self.assertEqual(meta["user_config"]["model_step"], 3)
            self.assertEqual(meta["total_batch_size"], 32)
            self.assertEqual(meta["supervised_tokens"], 32)  # 2 steps x 2 micros x 2 rows x 4
            self.assertIsNone(meta["val_bpb"])
            self.assertTrue(torch.isfinite(model(ids)).all())
            # Exercise the dataset-driven schedule with a second worker ahead of us.
            # The third reduction is the stop signal after one optimizer step.
            def reduce_max(tensor, op):
                if op == torch.distributed.ReduceOp.MAX:
                    if tensor.dtype == torch.float32:
                        tensor.fill_(0.875)
                    elif sync.call_count == 3:
                        tensor.fill_(1)
                else:
                    tensor.mul_(2)

            sft_args = ["scripts.chat_sft", "--device-type=cpu", f"--model-tag={tag}",
                        "--output-tag=epoch", "--eval-every=-1", "--chatcore-every=-1",
                        "--device-batch-size=2"]
            with patch.object(sys, "argv", sft_args), \
                    patch("nanochat.common.compute_init", return_value=(True, 0, 0, 2, torch.device("cpu"))), \
                    patch("nanochat.common.is_ddp_initialized", return_value=True), \
                    patch("nanochat.common.compute_cleanup"), \
                    patch("torch.distributed.all_reduce", side_effect=reduce_max) as sync:
                epoch = runpy.run_module("scripts.chat_sft", run_name="__main__")
            self.assertEqual(epoch["step"], 1)
            self.assertEqual(epoch["lrm"], 0.25)
            self.assertEqual(epoch["token_count"], 16)

    def make_model(self, architecture="llama"):
        config = GPTConfig(architecture=architecture, n_layer=2, n_head=2,
                           n_kv_head=1, n_embd=64, sequence_len=16, vocab_size=128)
        with torch.device("meta"):
            model = GPT(config)
        model.to_empty(device="cpu")
        model.init_weights()
        return model

    @torch.no_grad()
    def test_cache_and_shifted_masked_targets(self):
        model = self.make_model().eval()
        ids = torch.randint(0, 128, (2, 8))
        logits = model(ids)
        cache = KVCache(batch_size=2, num_heads=1, seq_len=8, head_dim=32,
                        num_layers=2, device=torch.device("cpu"), dtype=COMPUTE_DTYPE)
        model(ids[:, :5], kv_cache=cache)
        decoded = torch.cat([model(ids[:, i:i+1], kv_cache=cache) for i in range(5, 8)], 1)
        torch.testing.assert_close(decoded, logits[:, 5:], atol=1e-5, rtol=1e-4)
        self.assertEqual(cache.get_pos(), 8)
        targets = ids.roll(-1, 1)
        targets[:, :3] = -1
        targets[:, -1] = -1
        loss = model(ids, targets, loss_reduction="none").reshape_as(ids)
        self.assertTrue((loss[targets == -1] == 0).all())
        expected = F.cross_entropy(logits[:, 3:7].reshape(-1, 128), ids[:, 4:].reshape(-1))
        torch.testing.assert_close(model(ids, targets), expected)

    def test_base_to_sft_and_legacy_gpt(self):
        tokenizer = Mock()
        tokenizer.get_vocab_size.return_value = 128
        ids = torch.randint(0, 128, (2, 8))
        for arch, method in (("gpt", "ddp"), ("llama", "ddp"), ("llama", "diloco"), ("llama", "isoloco")):
            with self.subTest(arch=arch, method=method), tempfile.TemporaryDirectory() as folder:
                model = self.make_model(arch)
                optimizer = model.setup_optimizer(use_diloco=method != "ddp", diloco_H=1,
                                                  diloco_aggregation="isoloco" if method == "isoloco" else "mean")
                params = [p for group in optimizer.param_groups for p in group["params"]]
                self.assertCountEqual(list(map(id, params)), list(map(id, model.parameters())))
                model(ids, ids.roll(-1, 1)).backward()
                optimizer.step()
                config = asdict(model.config)
                if arch == "gpt":
                    del config["architecture"], config["intermediate_size"]
                save_checkpoint(folder, 1, model.state_dict(), None, {"step": 1, "model_config": config})
                with patch.dict("sys.modules", {"nanochat.tokenizer": Mock(get_tokenizer=lambda: tokenizer)}):
                    loaded, _, _ = build_model(folder, 1, torch.device("cpu"), "train")
                self.assertEqual(loaded.config, model.config)
                torch.testing.assert_close(loaded(ids), model(ids))
                before = loaded.lm_head.weight.detach().clone()
                sft = loaded.setup_optimizer()
                targets = ids.roll(-1, 1)
                targets[:, :4] = -1
                loaded(ids, targets).backward()
                sft.step()
                self.assertFalse(torch.equal(loaded.lm_head.weight, before))
                self.assertTrue(torch.isfinite(loaded(ids)).all())
