"""Train the transition model on a cache built by `transition.data build`.

    python -m transition.train --cache CACHE --out runs/NAME [--wandb PROJECT]
    torchrun --standalone --nproc-per-node GPUS -m transition.train ...   # on several GPUs

Each process trains on its share of --batch, so the batch, and with it the schedule, is the same on any number of
GPUs; the first process evaluates while the others wait. --batch counts sequences of --window generated steps.

Training holds long play in three ways: Diffusion Forcing on the history (--forcing), batches whose history the model
regenerated itself (--resample-history), and, in a fine-tune (--init), karts off the road (--road-height,
--height-drift) and item boxes and course objects out of place (--object-drift), each told how far it is from where
it should be.

Metrics go to stdout and OUT/log.jsonl, and to wandb with --wandb. On SIGTERM it saves a checkpoint and exits; started
again with the same --out, it resumes from it.
"""

import argparse
import json
import math
import os
import queue
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch

from transition.data import LAYOUT, MOTION, Races
from transition.evaluation import closed_loop, one_step, rollouts
from transition.model import TransitionModel, losses
from transition.parallel import agree, average, finish, setup, share

NEW_INPUTS = ("height_in", "box_own_in")  # layers that start at zero in a fine-tune that adds them
NEW_LR_SCALE = 10.0  # for them: a fine-tune's rate is too low to grow a layer from zero
MAP_LR_SCALE = 10.0  # each map cell is only updated when a kart drives over it
VAL_BATCHES = 32  # the same held-out sequences at every evaluation
STOP_EVERY = 10  # steps between asking every process whether to stop, which waits for the GPU


class Prefetcher:
    """Raw training sequences gathered in background threads, a few ahead: reading the cache is the slow part."""

    def __init__(self, races, size, rng, depth=4, threads=1):
        self.q = queue.Queue(depth * threads)

        def work(seed):
            r = np.random.default_rng([seed, rng.integers(1 << 31)])
            while True:
                self.q.put(races.sequences("train", size, r))

        for i in range(threads):
            threading.Thread(target=work, args=(i,), daemon=True).start()

    def get(self):
        return self.q.get()


def resampled_batch(races, model, raw, rng, noise, steps=8):
    """A batch whose every state after the first of each sequence's history the model regenerated from the true state
    before it, its flow starting part of the way along the true change (between half and 90%). Each step's past then
    holds the model's own kind of small motion errors, not piled up; every target is the true next state. Timers,
    classes, items and boxes stay true. Also returns the median shift of the regenerated positions, in game units."""
    inp, tgt = races.from_sequences(raw)
    t0 = float(rng.uniform(0.5, 0.9))
    n = max(1, round((1 - t0) * steps))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        inp["_enc"] = model.encode(inp)
        xk = model.resample_motion(inp, tgt, t0, n)
    k = raw["k"]
    B, W = k.shape[0], k.shape[1] - 1
    st = races.stats
    cur = k[:, :-1].reshape(B * W, *k.shape[2:])
    regenerated = cur[..., races.cont_cols] + (xk.float() * st["delta"][1] + st["delta"][0])
    nxt = k[:, 1:].reshape(B * W, *k.shape[2:]).clone()
    nxt[..., races.cont_cols[:MOTION]] = regenerated[..., :MOTION].to(nxt.dtype)
    nxt = races._unit_heading(nxt).reshape(B, W, *k.shape[2:])
    hist = k.clone()
    hist[:, 1:W] = nxt[:, : W - 1]
    inp, tgt = races.from_sequences(dict(raw, k=hist), noise, true_next=k[:, 1:])
    xz = [races.col["x"], races.col["z"]]
    return inp, tgt, (hist[:, 1:W][..., xz] - k[:, 1:W][..., xz]).norm(dim=-1).median()


class Log:
    """Metrics to stdout (a few), OUT/log.jsonl (all) and wandb (all, with --wandb)."""

    SHOWN = ("step", "train/total", "val/total", "lr", "windows_per_second", "rollout/position_error_1s")

    def __init__(self, args, out, run_id, config, main):
        self.main, self.file, self.wandb = main, out / "log.jsonl", None
        if args.wandb and main:
            import wandb

            run = wandb.init(project=args.wandb, name=args.name or out.name, id=run_id, resume="allow", config=config,
                             dir=str(out), group=args.group)  # fmt: skip
            wandb.define_metric("step")
            wandb.define_metric("*", step_metric="step")
            self.wandb, self.run_id = wandb, run.id
        else:
            self.run_id = run_id

    def __call__(self, logs):
        if not self.main:
            return
        with self.file.open("a") as f:
            f.write(json.dumps(logs) + "\n")
        if self.wandb is not None:
            self.wandb.log(logs)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in logs.items() if k in self.SHOWN}),
              flush=True)  # fmt: skip

    def finish(self):
        if self.wandb is not None:
            self.wandb.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", help="start from this checkpoint's weights and statistics; new layers start fresh")
    p.add_argument("--window", type=int, default=96, help="the steps the model sees")
    p.add_argument("--enc-depth", type=int, default=6, help="the encoder's layers")
    p.add_argument("--depth", type=int, default=4, help="the generator's layers")
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--forcing", type=float, default=0.5, help="the most Diffusion Forcing noise, in steps' changes")
    p.add_argument("--noise", type=float, default=0.03, help="history noise of resampled batches")
    p.add_argument("--resample-history", type=float, default=0.5, help="share of batches with resampled history")
    p.add_argument("--resample-start", type=int, default=5000, help="first step of resampled batches")
    p.add_argument("--road-height", action="store_true", help="tell each kart its height over the road")
    p.add_argument("--height-drift", type=float, default=0.0, help="game units karts are off the road, at most")
    p.add_argument("--object-drift", type=float, default=0.0, help="share of boxes and objects out of place")
    p.add_argument("--steps", type=int, default=160_000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup", type=int, default=3000)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--rollout-every", type=int, default=40_000)
    p.add_argument("--rollouts", type=int, default=256, help="held-out rollouts of 30 s per evaluation; a quarter of "
                   "them driven by the bot, which runs in Python, one kart at a time")  # fmt: skip
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="torch.compile the training step")
    p.add_argument("--prefetch-threads", type=int, default=4)
    p.add_argument("--device", default="cuda", help="cpu only to check that a cache trains")
    p.add_argument("--wandb", metavar="PROJECT", help="also log to this wandb project")
    p.add_argument("--name", help="the wandb run's name (default: the folder's)")
    p.add_argument("--group", help="the wandb group")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    world, rank, dev, cuda, main_process = setup(args.device)
    if args.batch % world:
        p.error(f"--batch {args.batch} does not split over {world} GPUs")
    batch = args.batch // world
    torch.manual_seed(args.seed)
    races = Races(args.cache, dev, args.window, args.forcing, args.height_drift, args.object_drift)
    model = TransitionModel(
        races.spec,
        races.boxes,
        args.width,
        args.depth,
        args.heads,
        args.enc_depth,
        args.window,
        road_height=args.road_height,
        box_own=bool(args.object_drift),
    ).to(dev)
    grids = [w for n, w in model.named_parameters() if n.startswith("map_grids")]
    new = [w for n, w in model.named_parameters() if n.startswith(NEW_INPUTS)] if args.init else []
    rest = [w for n, w in model.named_parameters() if not n.startswith("map_grids") and not any(w is q for q in new)]
    groups = [dict(params=rest, lr_scale=1.0), dict(params=grids, lr_scale=MAP_LR_SCALE, weight_decay=0.0)]
    if new:
        groups.append(dict(params=new, lr_scale=NEW_LR_SCALE))
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), fused=cuda)
    ckpt_path = out / "checkpoint.pt"
    step, run_id = 0, None
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        races.load_stats(ck["stats"])
        step, run_id = ck["step"], ck.get("wandb_id")
        for g in opt.param_groups:  # a checkpoint brings its own optimizer settings
            g["fused"], g["foreach"] = cuda, None
        for s in opt.state.values():
            s["step"] = s["step"].to(dev, torch.float32)
    elif args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        own = model.state_dict()
        same = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(same, strict=False)
        races.load_stats(ck["stats"])
        print(json.dumps(dict(init=len(same), fresh=len(own) - len(same))), flush=True)
    else:
        stats = {k: v.cpu() for k, v in races.fit_stats(seed=args.seed).items()} if main_process else None
        races.load_stats(share(stats, world))
    fits = ([races.fit_roads] if args.road_height and "roads" not in races.stats else []) + (
        [races.fit_box_own] if args.object_drift and "box_own" not in races.stats else []
    )
    if fits:
        if main_process:
            for fit in fits:
                fit(seed=args.seed)
        races.load_stats(share({k: v.cpu() for k, v in races.stats.items()} if main_process else None, world))
    if args.object_drift:
        races.own_restarts()
    torch.manual_seed(args.seed + step + rank)  # from here on each process draws its own noise

    params = sum(w.numel() for w in model.parameters())
    config = dict(vars(args), parameters=params, gpus=world, track=races.meta["track"], races=races.meta["races"])
    log = Log(args, out, run_id, config, main_process)
    if main_process:
        print(
            json.dumps(dict(parameters=params, train_windows=len(races.windows["train"]), resume_step=step)), flush=True
        )

    def lr_at(s):
        if s < args.warmup:
            return args.lr * s / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))))

    def save():
        tmp = out / "checkpoint.tmp"
        meta = {k: races.meta[k] for k in ("track", "laps", "item_types", "key_bits", *LAYOUT) if k in races.meta}
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), stats=races.stats, step=step, args=vars(args),
                        meta=meta, wandb_id=log.run_id), tmp)  # fmt: skip
        os.replace(tmp, ckpt_path)

    batches = Prefetcher(races, batch, np.random.default_rng([args.seed + step, rank]), threads=args.prefetch_threads)
    choose = np.random.default_rng(args.seed + 7 + step)  # the kind of batch: the same on every process
    resample_rng = np.random.default_rng([args.seed + 7 + step, rank])
    # Compiled for the training batches' one shape only; evaluation, of many shapes, runs the plain model.
    plain = compiled = {k: getattr(model, k) for k in ("forward", "encode")}
    loss_of, from_sequences = losses, races.from_sequences
    if args.compile:
        compiled = {k: torch.compile(f, dynamic=False) for k, f in plain.items()}
        loss_of, from_sequences = torch.compile(losses, dynamic=False), torch.compile(from_sequences, dynamic=False)

    def use(functions):
        for k, f in functions.items():
            setattr(model, k, f)

    acc, t0 = {}, time.time()
    while step < args.steps and not (step % STOP_EVERY == 0 and agree(stop["now"], world, dev)):
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["lr_scale"]
        model.train()
        use(compiled)
        raw = batches.get()
        resampled = args.resample_history and step >= args.resample_start and choose.random() < args.resample_history
        if resampled:
            inp, tgt, shift = resampled_batch(races, model, raw, resample_rng, args.noise)
        else:
            inp, tgt = from_sequences(raw, args.noise, forced=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            inp["_enc"] = model.encode(inp)
            L = loss_of(model, inp, tgt)
        if resampled:
            L["resampled_shift"] = shift
        opt.zero_grad(set_to_none=True)
        L["total"].backward()
        average([w.grad for w in model.parameters() if w.grad is not None], world)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + v.detach()
        if step % args.log_every == 0:
            average(acc.values(), world)
            logs = {f"train/{k}": (v / args.log_every).item() for k, v in acc.items()}
            logs |= dict(step=step, lr=lr_at(step), grad_norm=gn.item())
            logs |= dict(windows_per_second=args.log_every * args.batch / (time.time() - t0))
            log(logs)
            acc, t0 = {}, time.time()
        if main_process and (step % args.eval_every == 0 or step == args.steps):
            model.eval()
            use(plain)
            with torch.no_grad():
                val, rng = {}, np.random.default_rng(1234)
                for _ in range(VAL_BATCHES):
                    inp, tgt = races.batch("val", args.batch, rng)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                        for k, v in losses(model, inp, tgt).items():
                            val[k] = val.get(k, 0.0) + v.item() / VAL_BATCHES
            logs = {f"val/{k}": v for k, v in val.items()} | one_step(model, races) | dict(step=step)
            if step % args.rollout_every == 0 or step == args.steps:
                logs |= rollouts(model, races, n=args.rollouts)[0]
                if races.clean is not None and races.track_file.exists():
                    logs |= closed_loop(model, races, n=max(1, args.rollouts // 4))[0]
            log(logs)
            t0 = time.time()
        if main_process and step % args.ckpt_every == 0:
            save()
    if main_process:
        save()
        print(json.dumps(dict(stopped=step < args.steps, step=step)), flush=True)
    log.finish()
    finish(world)


if __name__ == "__main__":
    main()
