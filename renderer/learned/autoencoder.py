"""A convolutional autoencoder for kart-view frames: one frame to one latent, no temporal compression.

    python -m renderer.learned.autoencoder --data VIEWS --out runs/NAME [--wandb PROJECT]

256x192 frames become 32x24 latents of --latent-channels channels (8x per side). Trained on every
view of the races with views (the 8 kart views and the free camera) with L1 plus --lpips times
LPIPS on the reconstruction. A plain autoencoder, no KL term: at the end the latents' per-channel
mean and spread over training frames are measured and saved, and the renderer works on
latents normalized by them (encode() and decode() take and give normalized latents once they are set).

Under torchrun it trains data parallel, as renderer.learned.train does. Every --eval-every steps it saves
recorded and reconstructed held-out frames side by side in --out (eval_STEP.png). On SIGTERM it saves and exits;
started again with the same --out it resumes.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import signal
import time
from collections import OrderedDict
from pathlib import Path

import h5py
import torch
import torch.nn.functional as F
from torch import nn

from renderer.learned.common import Log, agree, columns, ema_update, finish, lr_at, options, psnr, save, setup, to_image
from renderer.learned.data import CHUNK, PER_CHUNK, split

VIEWS = 9  # 8 kart views and the free camera


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(32, cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1),
            nn.GroupNorm(32, cout), nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
        )  # fmt: skip
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.body(x)


class Autoencoder(nn.Module):
    """Levels of `channels`, halving the resolution between levels: 4 levels, 8x per side."""

    def __init__(self, latent_channels=16, channels=(64, 128, 256, 256), blocks=2):
        super().__init__()
        self.latent_channels = latent_channels
        enc = [nn.Conv2d(3, channels[0], 3, padding=1)]
        c = channels[0]
        for i, ch in enumerate(channels):
            for _ in range(blocks):
                enc.append(ResBlock(c, ch))
                c = ch
            if i < len(channels) - 1:
                enc.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        enc += [ResBlock(c, c), nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, latent_channels, 1)]
        self.encoder = nn.Sequential(*enc)
        dec = [nn.Conv2d(latent_channels, c, 3, padding=1), ResBlock(c, c)]
        for i, ch in enumerate(reversed(channels)):
            for _ in range(blocks):
                dec.append(ResBlock(c, ch))
                c = ch
            if i < len(channels) - 1:
                dec += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]
        dec += [nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1)]
        self.decoder = nn.Sequential(*dec)
        self.register_buffer("mean", torch.zeros(latent_channels))
        self.register_buffer("std", torch.ones(latent_channels))

    def encode(self, x):
        """Images (B, 3, H, W) in [-1, 1] to normalized latents (B, C, H / 8, W / 8)."""
        return (self.encoder(x) - self.mean[:, None, None]) / self.std[:, None, None]

    def decode(self, z):
        """Normalized latents to images in [-1, 1] (not clamped)."""
        return self.decoder(z * self.std[:, None, None] + self.mean[:, None, None])

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Frames(torch.utils.data.IterableDataset):
    """An endless stream of frames (192, 256, 3) uint8 from random chunks of random views of `paths`."""

    def __init__(self, paths, seed=0):
        self.paths, self.seed = list(paths), seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        files = OrderedDict()
        while True:
            path = rng.choice(self.paths)
            if path not in files:
                files[path] = h5py.File(path, "r")
                if len(files) > 32:
                    files.popitem(last=False)[1].close()
            frames = files[path]["frames"]
            start = rng.randrange(0, frames.shape[0], CHUNK)
            block = frames[start : start + CHUNK, rng.randrange(VIEWS)]
            for i in rng.sample(range(len(block)), min(PER_CHUNK, len(block))):
                yield block[i]


def fixed_frames(paths, n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        with h5py.File(rng.choice(paths), "r") as h:
            f = h["frames"]
            out.append(torch.from_numpy(f[rng.randrange(f.shape[0]), rng.randrange(VIEWS)]))
    return torch.stack(out)


def load(path, device="cpu"):
    """The trained autoencoder of a checkpoint, frozen, in eval mode."""
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    ae = Autoencoder(a["latent_channels"], tuple(a["channels"]), a["blocks"])
    ae.load_state_dict(ck["ema"])
    return ae.to(device).eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--latent-channels", type=int, default=16)
    p.add_argument("--channels", type=int, nargs="+", default=[64, 128, 256, 256])
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--batch", type=int, default=64, help="frames per process and step")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--lpips", type=float, default=0.5)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--eval-frames", type=int, default=512)
    p.add_argument("--stats-frames", type=int, default=4096, help="frames the latents' statistics are measured on")
    args = p.parse_args()

    stop = dict(now=False)
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    world, rank, dev, cuda, main_process = setup(args.device)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    races = split(args.data)
    if args.max_races:
        races = {k: v[: args.max_races] for k, v in races.items()}
    if main_process:
        val = to_image(fixed_frames(races["val"], args.eval_frames, args.seed).to(dev))
    batches = iter(
        torch.utils.data.DataLoader(
            Frames(races["train"], args.seed * 1000 + rank),
            batch_size=args.batch,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
            prefetch_factor=4 if args.workers > 0 else None,
        )
    )

    model = Autoencoder(args.latent_channels, tuple(args.channels), args.blocks).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    import lpips

    lpips_net = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    ckpt_path = out / "checkpoint.pt"
    step, run_id = 0, None
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, run_id = ck["step"], ck.get("wandb_id")
    forward = (
        torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev] if cuda else None) if world > 1 else model
    )
    forward = torch.compile(forward) if args.compile else forward
    params = sum(w.numel() for w in model.parameters())
    config = dict(vars(args), parameters=params, gpus=world, frames_per_step=world * args.batch)
    log = Log(args, out, run_id, config, main_process, ["autoencoder"])
    if main_process:
        print(json.dumps(dict(parameters=params, gpus=world, resume_step=step)), flush=True)

    def checkpoint():
        save(ckpt_path, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
             wandb_id=log.run_id, args=vars(args))  # fmt: skip

    @torch.no_grad()
    def evaluate():
        recs = torch.cat([ema(val[i : i + 64]).clamp(-1, 1) for i in range(0, len(val), 64)])
        lp = torch.cat([lpips_net(recs[i : i + 64], val[i : i + 64]).flatten() for i in range(0, len(val), 64)])
        logs = {"val/psnr": psnr(recs, val).mean().item(), "val/lpips": lp.mean().item()}
        # the area around the followed kart, 2x: where small details are
        zoom = lambda x: F.interpolate(x[:, :, 96:192, 64:192], scale_factor=2, mode="nearest")
        img, zoomed = columns(val[:8], recs[:8]), columns(zoom(val[:8]), zoom(recs[:8]))
        from PIL import Image

        Image.fromarray(img).save(out / f"eval_{step:07d}.png")
        media = {
            "media/reconstruction": lambda w: w.Image(img, caption="recorded | reconstructed"),
            "media/zoom": lambda w: w.Image(zoomed, caption="2x: recorded | reconstructed"),
        }
        return logs, media

    model.train()
    t0, seen = time.time(), 0
    while step < args.steps:
        if agree(stop["now"], world, dev):
            break
        x = to_image(next(batches).to(dev, non_blocking=True))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.warmup, args.steps)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            rec = forward(x)
        rec = rec.float()
        l1 = (rec - x).abs().mean()
        lp = lpips_net(rec, x).mean()
        loss = l1 + args.lpips * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if main_process:
            ema_update(ema, model, step, args.ema)
        step += 1
        seen += x.shape[0] * world
        if not main_process:
            continue
        if step % args.log_every == 0:
            dt = time.time() - t0
            log({"train/total": loss.item(), "train/l1": l1.item(), "train/lpips": lp.item(), "grad_norm": gnorm.item(),
                 "lr": lr_at(step, args.lr, args.warmup, args.steps), "samples_per_second": seen / dt, "step": step})  # fmt: skip
            t0, seen = time.time(), 0
        if step % args.ckpt_every == 0:
            checkpoint()
        if step % args.eval_every == 0 or step == args.steps:
            logs, media = evaluate()
            log(logs | {"step": step}, media)

    if main_process:
        if step >= args.steps:  # finished: measure the latents for the renderer
            with torch.no_grad():
                frames = to_image(fixed_frames(races["train"], args.stats_frames, args.seed + 1).to(dev))
                z = torch.cat([ema.encoder(frames[i : i + 64]) for i in range(0, len(frames), 64)])
                ema.mean.copy_(z.mean((0, 2, 3)))
                ema.std.copy_(z.std((0, 2, 3)).clamp_min(1e-4))
            print(json.dumps(dict(latent_mean=ema.mean.tolist(), latent_std=ema.std.tolist())), flush=True)
        checkpoint()
        log.finish()
        print(json.dumps(dict(stopped=bool(stop["now"]), step=step)), flush=True)
    finish(world)


if __name__ == "__main__":
    main()
