import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import exp


class TestExperimentLauncher(unittest.TestCase):
    def launch(self, cache, *args):
        with patch.object(sys, "argv", ["exp.py", *args]), patch.dict(
            os.environ, {"NANOCHAT_BASE_DIR": str(cache), "CUDA_VISIBLE_DEVICES": "0,1,2,3"}
        ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            exp.main()

    def test_methods_route_to_correct_trainers_and_pin_final_step(self):
        with tempfile.TemporaryDirectory() as cache, patch("exp.subprocess.run") as run:
            self.launch(cache, "ddp", "diloco", "isoloco", "--devices", "1,3")
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual(len(commands), 6)
            for i, method in enumerate(("ddp", "diloco", "isoloco")):
                base, sft = commands[2*i:2*i+2]
                tag = f"--model-tag={method}-d12-2gpu"
                self.assertIn(tag, base)
                self.assertIn(tag, sft)
                self.assertIn("--nproc_per_node=2", base)
                self.assertIn("--model-step=21400", sft)
                self.assertIn("scripts.chat_sft", sft)
            self.assertIn("--use-diloco=0", commands[0])
            self.assertIn("--diloco-aggregation=mean", commands[2])
            self.assertIn("--diloco-aggregation=isoloco", commands[4])
            self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "1,3")

    def test_sft_sweep_reuses_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as cache, patch("exp.subprocess.run") as run:
            cache = Path(cache)
            base = cache / "base_checkpoints" / "old-ddp"
            base.mkdir(parents=True)
            (base / "model_000500.pt").touch()
            config = cache / "sft.json"
            config.write_text(json.dumps({"sft": {"init-lr-frac": [0.4, 0.8]}}))
            self.launch(cache, "sft", "old-ddp", "--step", "500", "--config", str(config))
            for call, lr in zip(run.call_args_list, [0.4, 0.8], strict=True):
                self.assertIn("--model-tag=old-ddp", call.args[0])
                self.assertIn(f"--output-tag=old-ddp-step500-init-lr-frac-{lr}", call.args[0])
                self.assertIn("--model-step=500", call.args[0])

    def test_llama_smoke_is_isolated_and_pins_synchronized_step(self):
        with tempfile.TemporaryDirectory() as cache, patch("exp.subprocess.run") as run:
            self.launch(cache, "llama-isoloco", "--smoke")
            base, sft = [call.args[0] for call in run.call_args_list]
            self.assertIn("--architecture=llama", base)
            self.assertIn("--diloco-aggregation=isoloco", base)
            self.assertIn("--diloco-H=2", base)
            self.assertIn("--num-iterations=3", base)
            self.assertIn("--model-step=3", sft)
            self.assertIn("--num-iterations=2", sft)
            for command in (base, sft):
                self.assertIn("--model-tag=llama-isoloco-d9-4gpu-smoke", command)
                self.assertIn("--run=dummy", command)
                self.assertIn("--eval-every=-1", command)
            self.launch(cache, "llama-isoloco")
            formal = run.call_args_list[2].args[0]
            self.assertIn("--num-iterations=21400", formal)
            self.assertIn("--model-tag=llama-isoloco-d9-4gpu", formal)

    def test_launcher_only_checks_intermediate_intervals(self):
        with tempfile.TemporaryDirectory() as cache, patch("exp.subprocess.run") as run:
            config = Path(cache) / "short.json"
            for steps in (500, 501):
                config.write_text(json.dumps({"base": {"num-iterations": steps, "diloco-H": 200},
                                              "sft": {}, "experiments": {"short": {"method": "isoloco"}}}))
                if steps == 500:
                    self.launch(cache, "short", "--config", str(config), "--dry-run")
                else:
                    with self.assertRaises(SystemExit):
                        self.launch(cache, "short", "--config", str(config), "--dry-run")
            run.assert_not_called()

    def test_dry_run_and_preflight_never_start_partial_queue(self):
        with tempfile.TemporaryDirectory() as cache, patch("exp.subprocess.run") as run:
            self.launch(cache, "h-sweep", "--dry-run")
            with self.assertRaises(SystemExit):
                self.launch(cache, "ddp", "typo")
            existing = Path(cache) / "base_checkpoints" / "diloco-d12-4gpu"
            existing.mkdir(parents=True)
            (existing / "model_000001.pt").touch()
            with self.assertRaises(SystemExit):
                self.launch(cache, "ddp", "diloco")
            run.assert_not_called()

    def test_failed_base_stops_the_queue(self):
        with tempfile.TemporaryDirectory() as cache, patch("exp.subprocess.run",
                side_effect=subprocess.CalledProcessError(3, "base")) as run:
            with self.assertRaises(SystemExit) as caught:
                self.launch(cache, "h-sweep")
            self.assertEqual(caught.exception.code, 3)
            run.assert_called_once()
