"""What the autoencoder's and the renderers' trainers share: options, processes, logging, schedule, images."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

from transition.parallel import agree, finish, setup  # noqa: F401 (the trainers take them from here)


def options(p):
    """The options every trainer has."""
    p.add_argument("--data", required=True, help="the course's folder of races with views")
    p.add_argument("--out", required=True, help="the run's folder: its checkpoint, log and evaluation images")
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=16, help="processes reading the races")
    p.add_argument("--max-races", type=int, default=0, help="train on this many races only (0: all)")
    p.add_argument("--wandb", metavar="PROJECT", help="also log to this wandb project")
    p.add_argument("--name", help="the wandb run's name (default: the folder's)")
    p.add_argument("--group", help="the wandb group")


class Log:
    """Metrics to stdout, OUT/log.jsonl, and wandb with --wandb. Only the first process logs."""

    def __init__(self, args, out, run_id, config, main, tags):
        self.main, self.file, self.wandb, self.run_id = main, Path(out) / "log.jsonl", None, run_id
        if args.wandb and main:
            import wandb

            run = wandb.init(project=args.wandb, name=args.name or Path(out).name, id=run_id, resume="allow",
                             config=config, dir=str(out), group=args.group, tags=tags)  # fmt: skip
            wandb.define_metric("step")
            wandb.define_metric("*", step_metric="step")
            self.wandb, self.run_id = wandb, run.id

    def __call__(self, logs, media=None):
        """Log numbers, and with wandb `media` ({name: wandb object maker}, called only then)."""
        if not self.main:
            return
        numbers = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        with self.file.open("a") as f:
            f.write(json.dumps(numbers) + "\n")
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in numbers.items()}), flush=True)
        if self.wandb is not None:
            self.wandb.log(numbers | {k: make(self.wandb) for k, make in (media or {}).items()})

    def finish(self):
        if self.wandb is not None:
            self.wandb.finish()


def lr_at(step, lr, warmup, steps):
    """Linear warmup, then cosine decay to 0 at `steps`."""
    if step < warmup:
        return lr * step / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, steps - warmup))))


@torch.no_grad()
def ema_update(ema, model, step, decay):
    d = min(decay, (1 + step) / (10 + step))
    for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
        pe.lerp_(pm, 1 - d)


def save(path, **state):
    tmp = Path(path).with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def slim(checkpoint, out):
    """Keep what drawing needs from a training checkpoint (renderer or autoencoder): the EMA weights and the
    settings."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    torch.save(dict(ema=ck["ema"], args=ck["args"], step=ck["step"]), out)


def to_image(x):
    """uint8 (B, H, W, 3) to float (B, 3, H, W) in [-1, 1]."""
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1


def to_uint8(x):
    """float (..., 3, H, W) in [-1, 1] to uint8 (..., H, W, 3) on the CPU."""
    return ((x + 1) * 127.5).clamp(0, 255).byte().movedim(-3, -1).cpu().numpy()


def psnr(a, b):
    """Per image, a and b in [-1, 1]."""
    mse = ((a - b) ** 2).flatten(1).mean(1) / 4
    return 10 * torch.log10(1 / mse.clamp_min(1e-10))


def columns(*images):
    """Images (B, 3, H, W) side by side per example, examples stacked: uint8 (B * H, n * W, 3)."""
    return to_uint8(torch.cat([torch.cat(list(row), 2) for row in zip(*images, strict=True)], 1))
