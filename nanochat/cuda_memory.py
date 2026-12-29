"""Report this worker's PyTorch allocator usage without inter-rank communication."""

import gc

import torch


def _usage(device):
    return (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device),
            torch.cuda.max_memory_allocated(device))


def report_memory(device, rank, step, *, after_eval=None):
    """Sample periodically. Only release unused blocks after a full evaluation."""
    if device.type != "cuda":
        return
    mib = 1024 ** 2
    prefix = f"[rank{rank}] CUDA memory step={step}"
    if after_eval is not None:
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            before_alloc, before_reserved, _ = _usage(device)
            gc.collect()
            torch.cuda.empty_cache()
        prefix += (f" after={after_eval} before_allocated={before_alloc/mib:.1f}"
                   f" before_reserved={before_reserved/mib:.1f}")
    allocated, reserved, peak = _usage(device)
    if after_eval is not None:
        prefix += f" released={(before_reserved-reserved)/mib:.1f}"
    print(f"{prefix} allocated={allocated/mib:.1f} reserved={reserved/mib:.1f}"
          f" peak_allocated={peak/mib:.1f} MiB", flush=True)
