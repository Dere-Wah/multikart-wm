"""Train the kart renderer (model.py) on one course's races with views, with a trained autoencoder:

    python -m renderer.learned.train --data VIEWS --ae runs/AUTOENCODER/checkpoint.pt --out runs/NAME

The course comes from the folder's course.json (renderer.learned.course; none: Yoshi Falls with the default spec) and
is kept in the checkpoint. Frames are encoded on the fly by the frozen autoencoder. The denoiser is trained by flow matching
with x-prediction on the normalized latents (--pure-noise at t = 1: the 1-step regression output;
--drop without the state, for guidance), and the camera head on the camera recorded with each frame
(--camera-loss). For the first --camera-teacher-steps the entities are placed with the recorded camera,
then with the predicted one, as at playtime.

Every --eval-every steps the EMA weights draw a fixed set of held-out frames at 1 and --eval-steps
steps (predicted camera, fixed noise), decoded, and log PSNR and LPIPS against the recorded frames,
the camera head's errors (eye and target in game units, the followed kart's place on screen in
pixels). It saves recorded | autoencoder | 1 step | N steps side by side in --out (eval_STEP.png), and with wandb
also a clip of consecutive steps.

Data parallel under torchrun; on SIGTERM it saves and exits, and started again with the same --out it resumes.

main() trains any renderer with this one's autoencoder, course and flow: a KartTraining says what is
particular to it (renderer.free_camera.train has its own).
"""

from __future__ import annotations

import argparse
import copy
import json
import signal
import time
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from renderer.learned.autoencoder import load as load_ae
from renderer.learned.common import (
    Log,
    agree,
    columns,
    ema_update,
    finish,
    lr_at,
    options,
    psnr,
    save,
    setup,
    to_image,
    to_uint8,
)
from renderer.learned.course import Course
from renderer.learned.data import KartViews, clip, fixed_set, loader, split
from renderer.learned.features import DIST
from renderer.learned.model import KartRenderer, project, sample


class HeldOut(NamedTuple):
    """Held-out frames an evaluation draws, batched with their inputs."""

    frames: dict
    clip: dict  # consecutive steps of one view, for the video
    chase: bool = True  # views whose camera the camera head predicts: its errors are measured


class KartTraining:
    """What training the kart renderer takes that another renderer does differently."""

    doc = __doc__
    tag = "renderer"
    model = KartRenderer

    def options(self, p):
        p.add_argument("--camera-loss", type=float, default=1.0)
        p.add_argument("--camera-teacher-steps", type=int, default=10_000)

    def start(self, model, args, course):
        """Weights to begin a new run from: none, the model starts from scratch."""

    def dataset(self, paths, seed, course, args):
        return KartViews(paths, seed, course)

    def held_out(self, paths, course, args):
        """{name: HeldOut}. The set named "" is the one the renderer is judged by."""
        frames = fixed_set(paths, args.eval_frames, args.seed, course)
        return {"": HeldOut(frames, clip(paths[0], 0, 600, args.clip_steps, course))}

    def forward(self, net, zt, t, b, drop, step, args):
        """The network's outputs, the predicted clean latent first."""
        return net(zt, t, b, teacher=step < args.camera_teacher_steps, drop=drop)

    def losses(self, model, out, b, args):
        """{name: (loss, its weight)} beside the latent's error."""
        return {"camera": (model.camera_loss(out[1].float(), b["camera"]), args.camera_loss)}


def main(training=None):
    training = training or KartTraining()
    p = argparse.ArgumentParser(description=training.doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--ae", required=True, help="the autoencoder's checkpoint")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--depth", type=int, default=16)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--enc-depth", type=int, default=2)
    p.add_argument("--patch", type=int, default=2, help="latent cells per patch side")
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--batch", type=int, default=128, help="frames per process and step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument(
        "--rewarmup",
        type=int,
        default=0,
        help="after a resume, ramp the learning rate up from 0 over this many steps (to continue past --steps)",
    )
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--t-mean", type=float, default=0.0)
    p.add_argument("--t-std", type=float, default=1.0)
    p.add_argument("--pure-noise", type=float, default=0.1)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--eval-frames", type=int, default=1024)
    p.add_argument("--eval-steps", type=int, default=8)
    p.add_argument("--clip-steps", type=int, default=64)
    training.options(p)
    args = p.parse_args()

    stop = dict(now=False)
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    world, rank, dev, cuda, main_process = setup(args.device)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    races = split(args.data)
    course = Course.read(args.data)
    args.course = course.to_meta()  # kept with the checkpoint's settings
    if args.max_races:
        races = {k: v[: args.max_races] for k, v in races.items()}
    if main_process:
        on_device = lambda batch: {k: v.to(dev) for k, v in batch.items()}
        held_out = {
            name: h._replace(frames=on_device(h.frames), clip=on_device(h.clip))
            for name, h in training.held_out(races["val"], course, args).items()
        }
    dataset = training.dataset(races["train"], args.seed * 1000 + rank, course, args)
    batches = iter(loader(dataset, args.batch, args.workers))

    ae = load_ae(args.ae, dev)
    C = ae.latent_channels
    model = training.model(C, args.width, args.depth, args.heads, args.enc_depth, args.patch, course=course).to(dev)
    ckpt_path = out / "checkpoint.pt"
    if not ckpt_path.exists():
        training.start(model, args, course)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay, no_decay = [], []
    for n, w in model.named_parameters():
        (no_decay if w.dim() < 2 or "pos" in n or n.endswith("table") or n.startswith("null") else decay).append(w)
    opt = torch.optim.AdamW(
        [dict(params=decay, weight_decay=args.weight_decay), dict(params=no_decay, weight_decay=0.0)],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    import lpips

    lpips_net = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False) if main_process else None
    step, run_id = 0, None
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, run_id = ck["step"], ck.get("wandb_id")
    resumed_at = step

    def lr_now(s):
        lr = lr_at(s, args.lr, args.warmup, args.steps)
        if args.rewarmup and resumed_at:
            lr *= min(1.0, (s - resumed_at + 1) / args.rewarmup)
        return lr

    forward = (
        torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev] if cuda else None) if world > 1 else model
    )
    forward = torch.compile(forward) if args.compile else forward
    params = sum(w.numel() for w in model.parameters())
    config = dict(vars(args), parameters=params, gpus=world, frames_per_step=world * args.batch, latent_channels=C)
    log = Log(args, out, run_id, config, main_process, [training.tag, course.track])
    if main_process:
        print(json.dumps(dict(parameters=params, gpus=world, resume_step=step)), flush=True)

    def checkpoint():
        save(ckpt_path, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
             wandb_id=log.run_id, args=vars(args), ae=args.ae)  # fmt: skip

    @torch.no_grad()
    def encode(images):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            return torch.cat([ae.encode(images[i : i + 128]).float() for i in range(0, len(images), 128)])

    @torch.no_grad()
    def decode(z):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            return torch.cat([ae.decode(z[i : i + 128]).float().clamp(-1, 1) for i in range(0, len(z), 128)])

    @torch.no_grad()
    def draw(c, steps, noise):
        outs = []
        for i in range(0, noise.shape[0], 128):
            ci = {k: v[i : i + 128] for k, v in c.items() if k != "image"}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
                outs.append(sample(ema, ci, steps, noise[i : i + 128]).float())
        return decode(torch.cat(outs))

    def camera_errors(val):
        """The camera head's: eye and target in game units, the followed kart's place on screen in pixels."""
        cam, true = ema.predict_camera(val), val["camera"]
        origin = torch.zeros(len(true), 1, 3, device=dev)
        kart = project(cam, origin)[0] - project(true, origin)[0]
        return dict(
            camera_eye_error=((cam[:, 0:3] - true[:, 0:3]).norm(dim=-1) * DIST).mean().item(),
            camera_target_error=((cam[:, 3:6] - true[:, 3:6]).norm(dim=-1) * DIST).mean().item(),
            camera_kart_pixel_error=kart.norm(dim=-1).median().item(),
        )

    @torch.no_grad()
    def evaluate():
        logs, media = {}, {}
        for name, held in held_out.items():
            more, shown = evaluate_on(name, *held)
            logs, media = logs | more, media | shown
        return logs, media

    def evaluate_on(name, val, video, chase):
        logs, outs, media = {}, {}, {}
        section = f"{name}/" if name else ""
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        real = to_image(val["image"])
        n = real.shape[0]
        noise = torch.randn(n, C, 24, 32, generator=gen, device=dev)
        recon = decode(encode(real))
        logs[f"val/{section}psnr_autoencoder"] = psnr(recon, real).mean().item()
        for steps in (1, args.eval_steps):
            pred = draw(val, steps, noise)
            outs[steps] = pred
            logs[f"val/{section}psnr_{steps}step"] = psnr(pred, real).mean().item()
            lp = torch.cat([lpips_net(pred[i : i + 64], real[i : i + 64]).flatten() for i in range(0, n, 64)])
            logs[f"val/{section}lpips_{steps}step"] = lp.mean().item()
        if chase:
            logs |= {f"val/{section}{k}": v for k, v in camera_errors(val).items()}

        from PIL import Image

        img = columns(real[:12], recon[:12], outs[1][:12], outs[args.eval_steps][:12])
        Image.fromarray(img).save(out / f"eval_{name}{'_' * bool(name)}{step:07d}.png")
        cap = f"recorded | autoencoder | 1 step | {args.eval_steps} steps"
        media[f"media/{section}eval"] = lambda w: w.Image(img, caption=cap)
        if log.wandb is not None:
            vnoise = torch.randn(1, C, 24, 32, generator=gen, device=dev).expand(video["image"].shape[0], -1, -1, -1)
            cols = [to_image(video["image"]), draw(video, 1, vnoise), draw(video, args.eval_steps, vnoise)]
            frames = to_uint8(torch.cat(cols, 3)).transpose(0, 3, 1, 2)
            cap_clip = f"recorded | 1 step | {args.eval_steps} steps"
            media[f"media/{section}clip"] = lambda w: w.Video(frames, fps=15, format="mp4", caption=cap_clip)
        return logs, media

    model.train()
    t0, seen, wait = time.time(), 0, 0.0
    while step < args.steps:
        if agree(stop["now"], world, dev):
            break
        tw = time.time()
        b = next(batches)
        wait += time.time() - tw
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        x = encode(to_image(b.pop("image")))
        B = x.shape[0]
        t = torch.sigmoid(torch.randn(B, device=dev) * args.t_std + args.t_mean)
        t = torch.where(torch.rand(B, device=dev) < args.pure_noise, torch.ones_like(t), t)
        zt = (1 - t[:, None, None, None]) * x + t[:, None, None, None] * torch.randn_like(x)
        drop = torch.rand(B, device=dev) < args.drop
        for g in opt.param_groups:
            g["lr"] = lr_now(step)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            pred = training.forward(forward, zt, t, b, drop, step, args)
        loss_x = F.mse_loss(pred[0].float(), x)
        losses = training.losses(model, pred, b, args)
        loss = loss_x + sum(weight * value for value, weight in losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if main_process:
            ema_update(ema, model, step, args.ema)
        step += 1
        seen += B * world
        if not main_process:
            continue
        if step % args.log_every == 0:
            dt = time.time() - t0
            logs = {"train/total": loss.item(), "train/latent_mse": loss_x.item(),
                    **{f"train/{name}": value.item() for name, (value, _) in losses.items()},
                    "grad_norm": gnorm.item(), "lr": lr_now(step),
                    "samples_per_second": seen / dt, "data_wait_share": wait / dt, "step": step}  # fmt: skip
            log(logs)
            t0, seen, wait = time.time(), 0, 0.0
        if step % args.ckpt_every == 0:
            checkpoint()
        if step % args.eval_every == 0 or step == args.steps:
            logs, media = evaluate()
            log(logs | {"step": step}, media)
    if main_process:
        checkpoint()
        log.finish()
        print(json.dumps(dict(stopped=bool(stop["now"]), step=step)), flush=True)
    finish(world)


if __name__ == "__main__":
    main()
