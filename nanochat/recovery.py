"""Rolling training snapshots. Final inference checkpoints use checkpoint_manager."""

import json
from pathlib import Path
import random


def complete_steps(directory, world_size):
    """Only rank zero publishes a manifest, after every rank closes its file."""
    for manifest in sorted(directory.glob("step-*.json"), reverse=True):
        try:
            step = int(manifest.stem.split("-")[1])
            sizes = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(sizes, list) and len(sizes) == world_size and all(
                (directory / f"{step}-{rank}.pt").stat().st_size == size > 0
                for rank, size in enumerate(sizes)
            ):
                yield step
        except (FileNotFoundError, ValueError, TypeError):
            continue


def prune_snapshots(directory, world_size, keep=None):
    """Remove only generated snapshot files, after a successful replacement."""
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        prefix = path.stem.removeprefix("step-").split("-")[0]
        if not prefix.isdigit() or int(prefix) == keep:
            continue
        step = int(prefix)
        if path.name in (f"step-{step:012d}.json", f"step-{step:012d}.tmp"):
            path.unlink()
        elif any(path.name in (f"{step}-{rank}.pt", f"{step}-{rank}.tmp") for rank in range(world_size)):
            path.unlink()


class Recovery:
    """Each worker owns its optimizer, unsynchronized weights and prefetched data."""

    def __init__(self, args, rank, world_size):
        self.directory = Path(args.recovery_dir) if args.recovery_dir else None
        self.rank = rank
        self.world_size = world_size
        self.interval = args.save_every
        self.step = args.recovery_step
        if self.step and not self.directory:
            raise ValueError("--recovery-step requires --recovery-dir")

    def due(self, step):
        return (self.directory is not None and self.interval > 0
                and step > self.step and step % self.interval == 0)

    def save(self, step, model, optimizer, scaler, x, y, data, **loop):
        import torch
        import torch.distributed as dist

        self.directory.mkdir(parents=True, exist_ok=True)
        state = {
            "step": step, "rank": self.rank, "world_size": self.world_size,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "x": x.cpu(), "y": y.cpu(), "data": data, "loop": loop,
            "random": random.getstate(), "rng": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(x.device) if x.is_cuda else None,
        }
        path = self.directory / f"{step}-{self.rank}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)
        if self.world_size > 1:
            dist.barrier()
        if self.rank == 0:
            sizes = [(self.directory / f"{step}-{rank}.pt").stat().st_size
                     for rank in range(self.world_size)]
            manifest = self.directory / f"step-{step:012d}.json"
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(sizes), encoding="utf-8")
            temporary.replace(manifest)
            print(f"Recovery checkpoint complete: step {step}", flush=True)
            prune_snapshots(self.directory, self.world_size, keep=step)
        if self.world_size > 1:
            dist.barrier()

    def restore(self, model, optimizer, scaler, device):
        import torch

        path = self.directory / f"{self.step}-{self.rank}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["step"], state["rank"], state["world_size"]) != (self.step, self.rank, self.world_size):
            raise ValueError(f"Mismatched recovery state: {path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(state["scaler"])
        random.setstate(state["random"])
        torch.set_rng_state(state["rng"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], device)
        return state["x"].to(device), state["y"].to(device), state["data"], state["loop"]
