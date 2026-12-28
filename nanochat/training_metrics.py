"""Per-step CSV for managed runs. Batch rank statistics at synchronization points."""

import csv
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist


class TrainingMetrics:
    def __init__(self, recovery, device, batch_size, state=None):
        self.rank = recovery.rank
        self.world = recovery.world_size
        self.device = device
        self.batch_size = batch_size
        self.path = recovery.directory.parent / "metrics.csv"
        self.columns = ["step", "loss_raw", "loss_smooth", "loss_std", "val_bpb",
                        "lr", "lr_multiplier", "tokens", "loss_tokens", "time_s",
                        "wall_time_s", "outer_round", "outer_sync"]
        self.columns += [f"loss_rank_{i}" for i in range(self.world)]
        state = state or {}
        self.pending = state.get("pending", [])
        self.stats = [s.to(device) for s in state.get("stats", [])]
        self.micro = []
        self.elapsed = state.get("elapsed", 0.0)
        self.start = time.perf_counter() - state.get("wall", 0.0)
        self.ema = state.get("ema", 0.0)
        self.samples = state.get("samples", 0)
        self.loss_tokens = state.get("loss_tokens", 0)
        if self.rank == 0:
            # A failed attempt may have logged beyond the last durable snapshot.
            # Pending steps are restored from the snapshot and will be written again.
            through = recovery.step - len(self.pending)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".csv.tmp")
            with tmp.open("w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=self.columns)
                writer.writeheader()
                if recovery.step and self.path.exists():
                    with self.path.open(encoding="utf-8", newline="") as src:
                        for row in csv.DictReader(src):
                            if int(row["step"]) > through:
                                break
                            writer.writerow(row)
            tmp.replace(self.path)

    def state_dict(self):
        return dict(pending=self.pending, stats=self.stats, elapsed=self.elapsed,
                    wall=time.perf_counter() - self.start, ema=self.ema,
                    samples=self.samples, loss_tokens=self.loss_tokens)

    def add(self, loss, count):
        # The model returns mean CE over non-ignored targets in this microbatch.
        self.micro.append((loss.detach(), count))

    def finish_step(self, step, optimizer, lrm, dt):
        losses, counts = zip(*self.micro)
        losses = torch.stack(losses).double()
        counts = torch.stack(counts) if torch.is_tensor(counts[0]) else losses.new_tensor(counts)
        nll = torch.where(counts > 0, losses * counts, 0).sum()
        self.stats.append(torch.stack((nll, counts.sum())))
        self.micro.clear()
        self.elapsed += dt
        lr = next(group["lr"] for group in optimizer.param_groups if group["kind"] != "adamw")
        self.pending.append(dict(step=step, lr=lr, lr_multiplier=lrm, tokens=step * self.batch_size,
                                 time_s=self.elapsed, wall_time_s=time.perf_counter() - self.start))

    def publish(self, step, optimizer, final, val_bpb):
        if not self.pending:
            if self.rank == 0 and step == 0 and val_bpb is not None:
                self._write([dict(step=0, tokens=0, loss_tokens=0, time_s=0, wall_time_s=0, val_bpb=val_bpb)])
            return
        row = self.pending[-1]
        row["val_bpb"] = val_bpb
        diloco = hasattr(optimizer, "inner_step_count")
        if diloco:
            inner = optimizer.inner_step_count
            row["outer_round"] = (inner + optimizer.H - 1) // optimizer.H
            row["outer_sync"] = int(inner > 0 and optimizer.last_sync_step == inner)
            if not final and not row["outer_sync"]:
                return
        elif not final and step % 10 and val_bpb is None:
            return

        local = torch.stack(self.stats).contiguous()
        if self.world > 1:
            gathered = [torch.empty_like(local) for _ in range(self.world)]
            dist.all_gather(gathered, local)
        else:
            gathered = [local]
        if self.rank == 0:
            for row, workers in zip(self.pending, torch.stack(gathered, dim=1).tolist(), strict=True):
                self._summarize(row, workers)
            self._write(self.pending)
        self.pending.clear()
        self.stats.clear()

    def _summarize(self, row, workers):
        means = []
        for rank, (nll, count) in enumerate(workers):
            if count:
                means.append(nll / count)
                row[f"loss_rank_{rank}"] = means[-1]
        total = int(sum(count for _, count in workers))
        self.loss_tokens += total
        row["loss_tokens"] = self.loss_tokens
        if not total:
            return
        raw = sum(nll for nll, _ in workers) / total
        mean = sum(means) / len(means)
        row["loss_std"] = math.sqrt(sum((v - mean)**2 for v in means) / len(means))
        row["loss_raw"] = raw
        if math.isfinite(raw):
            self.ema = 0.9 * self.ema + 0.1 * raw
            self.samples += 1
            row["loss_smooth"] = self.ema / (1 - 0.9**self.samples)

    def _write(self, rows):
        with self.path.open("a", encoding="utf-8", newline="") as out:
            csv.DictWriter(out, fieldnames=self.columns).writerows(rows)
