from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from nanochat.cuda_memory import report_memory


def test_cpu_skips_cleanup():
    with patch("nanochat.cuda_memory.torch.cuda") as cuda, patch("nanochat.cuda_memory.gc.collect") as collect:
        report_memory(torch.device("cpu"), 0, 10, after_eval="CORE")
        assert not cuda.mock_calls
        collect.assert_not_called()


@pytest.mark.parametrize("event", [None, "CORE", "ChatCORE"])
def test_memory_report(event, capsys):
    device = torch.device("cuda:2")
    mib = 1024 ** 2
    with patch("nanochat.cuda_memory.torch.cuda") as cuda, patch("nanochat.cuda_memory.gc.collect") as collect:
        cuda.device.return_value = nullcontext()
        cuda.memory_allocated.return_value = 3 * mib
        cuda.memory_reserved.side_effect = [9 * mib, 5 * mib]
        cuda.max_memory_allocated.return_value = 8 * mib
        report_memory(device, 2, 500, after_eval=event)
        line = capsys.readouterr().out
        assert "[rank2] CUDA memory step=500" in line
        assert "allocated=3.0" in line and "peak_allocated=8.0" in line
        cuda.reset_peak_memory_stats.assert_not_called()
        if event:
            cuda.device.assert_called_once_with(device)
            cuda.synchronize.assert_called_once_with(device)
            collect.assert_called_once_with()
            cuda.empty_cache.assert_called_once_with()
            assert f"after={event}" in line and "released=4.0" in line and "reserved=5.0" in line
        else:
            cuda.synchronize.assert_not_called()
            collect.assert_not_called()
            cuda.empty_cache.assert_not_called()
            assert "released=" not in line
