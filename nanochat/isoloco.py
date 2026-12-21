"""IsoLoCo outer update for the averaged pseudo-gradients supplied by DiLoCoWrapper.

Adapted from src/tplr/isocloco.py in https://github.com/shoroi/isoloco.
Copyright (c) 2025 tplr.ai
Copyright (c) 2026 Stefan Horoi, Benjamin Thérien, Guy Wolf, Eugene Belilovsky

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
import torch.distributed as dist


def _isotropic_matrix(matrix):
    # A rank-deficient matrix has non-unique singular vectors in its null space.
    # Compute the projection once so every worker applies the same update.
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if not distributed or dist.get_rank() == 0:
        work = matrix.float() if matrix.dtype in (torch.float16, torch.bfloat16) else matrix
        u, singular_values, vh = torch.linalg.svd(work, full_matrices=False)
        projected = ((u @ vh) * singular_values.mean()).to(matrix.dtype).contiguous()
    else:
        projected = torch.empty_like(matrix, memory_format=torch.contiguous_format)
    if distributed:
        dist.broadcast(projected, src=0)
    return projected


class IsoLoCo(torch.optim.Optimizer):
    """Exact ISO-C on all 2D parameters, including embeddings and the LM head."""

    def __init__(self, params, lr, momentum, nesterov, orthogonalize_object):
        if orthogonalize_object not in ("gradient", "update"):
            raise ValueError(f"Unknown IsoLoCo orthogonalization target: {orthogonalize_object}")
        if lr < 0 or momentum < 0 or (nesterov and momentum == 0):
            raise ValueError("Invalid outer learning rate or momentum for IsoLoCo")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov))
        self.orthogonalize_object = orthogonalize_object

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for param in group["params"]:
                update = param.grad
                if update is None:
                    continue
                if param.ndim == 2 and self.orthogonalize_object == "gradient":
                    update = _isotropic_matrix(update)
                momentum = group["momentum"]
                if momentum:
                    state = self.state[param]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(update)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(update)
                    update = update.add(buf, alpha=momentum) if group["nesterov"] else buf
                if param.ndim == 2 and self.orthogonalize_object == "update":
                    update = _isotropic_matrix(update)
                param.add_(update, alpha=-group["lr"])
