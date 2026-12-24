"""Held-out evaluation of a transition model, and the long-play report.

One step: from true histories of held-out races, sample the next state and compare it with the recorded one, in game
units, against two baselines that need no model: "no change" (the next step equals this one) and "constant velocity"
(positions keep their last step's motion). Events: how many of the recorded drift starts, falls, hits, item pickups and
lap crossings the sampled step has (recall), and how many of its events are real (precision).

Rollouts: from a true history the model plays on its own predictions while the karts keep their recorded keys; closed
loop: the bot drives every kart from the predicted state, as players react to what they see.

The long-play report measures, per 15 s window of rollouts minutes long, next to the recorded races:

    teleports        karts moving further in one step than a kart can (TELEPORT units), outside falls and Lakitu's
                     rescue, per kart-minute
    floating         share of kart-steps above any ground the recordings show there (FLOAT units over the highest calm
                     kart seen at or below that height in that cell of the course), outside falls and rescues
    out of place     share of item boxes, and of course objects, more than ASTRAY units outside where the recordings
                     ever show them: for what stays in place, away from its place
    item teleports   live items moving further in one step than an item can, per minute

    python -m transition.evaluation --cache CACHE --checkpoint runs/NAME/checkpoint.pt --seconds 180 --out report.json

A share that grows with time is an error that adds up.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from transition.model import Cache
from transition.state.fields import KARTS

HORIZONS = {"1s": 15, "4s": 60, "10s": 150, "30s": 450}
DEFAULT_COURSE = dict(x=(-2700, 1800), y=(300, 1400), z=(-1800, 1400))  # Yoshi Falls, with the default spec
BOT_KEYS = {"up": "A", "down": "B", "left": "LEFT", "right": "RIGHT", "drift": "R", "item": "L"}
NO_ITEM = 19
TELEPORT = 60.0  # game units per step: top speed is about 30
ITEM_TELEPORT = 200.0  # a thrown shell covers about 60 per step
FLOAT = 40.0  # game units above the highest calm kart recorded in the cell
CELL = 16.0  # game units
ASTRAY = 20.0  # game units


def on_course(races, x, y, z):
    """Whether positions are within the course: Yoshi Falls' box with the default spec, else the x, z extent of the
    course's own spec (any height)."""
    if races.spec.default:
        b = DEFAULT_COURSE
        return (x > b["x"][0]) & (x < b["x"][1]) & (y > b["y"][0]) & (y < b["y"][1]) & (z > b["z"][0]) & (z < b["z"][1])
    x0, z0, w, h = races.spec.map_extent
    return (x > x0) & (x < x0 + w) & (z > z0) & (z < z0 + h)


def _events(races, cur, nxt):
    c = races.col
    return dict(
        drift_start=(cur[..., c["drift"]] == 0) & (nxt[..., c["drift"]] != 0),
        fall=(cur[..., c["falling"]] == 0) & (nxt[..., c["falling"]] > 0),
        hit=(cur[..., c["hit"]] == 0) & (nxt[..., c["hit"]] > 0),
        item_pickup=(cur[..., c["item"]] == NO_ITEM) & (nxt[..., c["item"]] != NO_ITEM),
        lap_crossing=nxt[..., c["lap"]] > cur[..., c["lap"]],
    )


@torch.no_grad()
def one_step(model, races, n=8192, steps=8, seed=0):
    w = races.windows["val"]
    idx = np.sort(w[np.random.default_rng(seed).integers(0, len(w), n)])
    preds = []
    for chunk in np.array_split(idx, max(1, len(idx) // 64)):
        inp, _ = races.window_of(chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.sample(inp, steps)
        state = (races.take(name, chunk) for name in ("kart", "items", "boxes", "race"))
        preds.append(races.next_state(*state, pred)[0])
    pred = torch.cat(preds)
    cur, true, prev = races.take("kart", idx), races.take("kart", idx + 1), races.take("kart", idx - 1)
    c = races.col
    xyz = [c["x"], c["y"], c["z"]]
    calm = (cur[..., c["falling"]] == 0) & (cur[..., c["rescue"]] == 0) & (true[..., c["rescue"]] == 0)
    m = {}
    guesses = dict(
        model=pred[..., xyz],
        no_change=cur[..., xyz],
        constant_velocity=cur[..., xyz] + (cur[..., xyz] - prev[..., xyz]),
    )
    for name, guess in guesses.items():
        m[f"one_step/position_error_{name}"] = (guess - true[..., xyz]).norm(dim=-1)[calm].mean().item()
    for name, guess in (("model", pred), ("no_change", cur)):
        m[f"one_step/speed_error_{name}"] = (guess[..., c["speed"]] - true[..., c["speed"]]).abs()[calm].mean().item()
        head = lambda k: 2 * torch.atan2(k[..., c["qy"]], k[..., c["qw"]])
        d = torch.remainder(head(guess) - head(true) + np.pi, 2 * np.pi) - np.pi
        m[f"one_step/heading_error_deg_{name}"] = d.abs()[calm].mean().item() * 180 / np.pi
    ev_true, ev_pred = _events(races, cur, true), _events(races, cur, pred)
    for name, t in ev_true.items():
        p = ev_pred[name]
        m[f"events/{name}_recall"] = ((t & p).sum() / t.sum().clamp_min(1)).item()
        m[f"events/{name}_precision"] = ((t & p).sum() / p.sum().clamp_min(1)).item()
    return m


def _starts(races, n, horizon, seed):
    rng = np.random.default_rng(seed)
    starts = []
    for r in rng.choice(races.val_races, n):
        a, b = races.offsets[r], races.offsets[r + 1]
        if b - a >= horizon + races.reach + 3:
            starts.append(a + rng.integers(races.reach, b - a - horizon - 1))
    return np.array(starts)


@torch.no_grad()
def _play(model, races, starts, horizon, steps, keys_of):
    """Rollouts from `starts`; keys_of(h, karts) gives the keys of step h (B, 8) from the current karts."""
    hist = starts[:, None] + np.arange(-races.reach, 1)
    hist_k, hist_i, hist_b = races.take("kart", hist), races.take("items", hist), races.take("boxes", hist)
    race = races.take("race", starts)
    r = races.race_of(starts)
    chars, models = races.characters[r], races.kart_models[r]
    past_keys = races.take("keys", hist[:, :-1]).long()  # the keys after each history step but the last
    cache = Cache(model.window)
    out = dict(kart=[], items=[], boxes=[])
    for h in range(horizon):
        keys = keys_of(h, hist_k[:, -1])
        keys_hist = torch.cat([past_keys, keys[:, None]], 1)
        inp = races.encode_history(hist_k, hist_i, hist_b, race, keys_hist, chars, models)
        past_keys = keys_hist[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if h == 0:
                model.prime(inp, cache)
            p = model.play(inp, cache, steps)
        nk, ni, nb, race = races.next_state(hist_k[:, -1], hist_i[:, -1], hist_b[:, -1], race, p)
        hist_k = torch.cat([hist_k[:, 1:], nk[:, None]], 1)
        hist_i = torch.cat([hist_i[:, 1:], ni[:, None]], 1)
        hist_b = torch.cat([hist_b[:, 1:], nb[:, None]], 1)
        for name, x in (("kart", nk), ("items", ni), ("boxes", nb)):
            out[name].append(x)
    return {name: torch.stack(x, 1) for name, x in out.items()}  # (B, horizon, ...)


@torch.no_grad()
def rollouts(model, races, n=64, horizon=450, steps=8, seed=0):
    """Rollouts on the recorded keys from n held-out starting points: (metrics, played and recorded arrays)."""
    starts = _starts(races, n, horizon, seed)
    future = starts[:, None] + np.arange(horizon + 1)
    keys_all, true_all = races.take("keys", future).long(), races.take("kart", future)
    played = _play(model, races, starts, horizon, steps, lambda h, _: keys_all[:, h])
    pred, true = played["kart"], true_all[:, 1:]
    c = races.col
    xyz = [c["x"], c["y"], c["z"]]
    start_k, prev_k = true_all[:, 0], races.take("kart", starts - 1)
    m = {}
    err = (pred[..., xyz] - true[..., xyz]).norm(dim=-1)
    ahead = torch.arange(1, horizon + 1, device=races.device)[None, :, None, None]
    err_cv = (start_k[:, None, :, xyz] + (start_k - prev_k)[:, None, :, xyz] * ahead - true[..., xyz]).norm(dim=-1)
    for name, h in HORIZONS.items():
        if h <= horizon:
            m[f"rollout/position_error_{name}"] = err[:, h - 1].median().item()
            m[f"rollout/position_error_{name}_constant_velocity"] = err_cv[:, h - 1].median().item()
    m["rollout/karts_on_course"] = on_course(races, *(pred[:, -1, :, c[a]] for a in "xyz")).float().mean().item()
    minutes = len(starts) * KARTS * horizon / 15 / 60
    for name, field in (("falls", "falling"), ("drifts", "drift"), ("hits", "hit")):
        for which, s in (("model", pred), ("recorded", true)):
            on = s[..., c[field]] != 0
            m[f"rollout/{name}_per_kart_minute_{which}"] = ((on[:, 1:] & ~on[:, :-1]).sum() / minutes).item()
    later = starts[:, None] + np.arange(1, horizon + 1)
    recorded = dict(kart=true, items=races.take("items", later), boxes=races.take("boxes", later))
    return m, played, recorded


@torch.no_grad()
def closed_loop(model, races, n=64, horizon=450, steps=8, seed=0):
    """Rollouts where every kart is driven by a good driver (the races' bot, Style.clean) reading the predicted state;
    the recorded keys are not used. Event rates are compared with the good drivers of the recorded races over the same
    windows. Returns (metrics, played arrays)."""
    from recorder.bot.driver import ACTION_KEYS, Driver, Style
    from recorder.bot.track import Track

    track = Track.load(races.track_file)
    bits = np.array([races.meta["key_bits"][BOT_KEYS[a]] for a in ACTION_KEYS], np.int64)
    starts = _starts(races, n, horizon, seed)
    B, c = len(starts), races.col
    drivers = [
        Driver(
            track,
            Style.clean(np.random.default_rng([seed, b, k]), items=True),
            np.random.default_rng([seed, b, k, 1]),
            15,
        )
        for b in range(B)
        for k in range(KARTS)
    ]

    def keys_of(h, karts):
        cur = karts.float().cpu().numpy().reshape(B * KARTS, -1)
        th = 2 * np.arctan2(cur[:, c["qy"]], cur[:, c["qw"]])
        keys = np.zeros(B * KARTS, np.int64)
        for j in range(B * KARTS):
            kart = dict(
                location=cur[j, [c["x"], c["y"], c["z"]]], forward=np.array([np.sin(th[j]), 0.0, np.cos(th[j])])
            )
            kart["speed"] = float(cur[j, c["speed"]])
            if "up_x" in c:
                kart.update(heading=th[j], up=cur[j, [c["up_x"], c["up_y"], c["up_z"]]])
            keys[j] = (drivers[j].act(kart, h) * bits).sum()
        return torch.from_numpy(keys.reshape(B, KARTS)).to(races.device)

    played = _play(model, races, starts, horizon, steps, keys_of)
    pred = played["kart"]
    true = races.take("kart", starts[:, None] + np.arange(1, horizon + 1))
    clean = torch.from_numpy(races.clean[races.race_of_np[starts]]).to(races.device)  # (B, 8)
    minutes, clean_minutes = B * KARTS * horizon / 15 / 60, clean.sum().item() * horizon / 15 / 60
    m = {}
    for name, field in (("falls", "falling"), ("drifts", "drift"), ("hits", "hit")):
        on = pred[..., c[field]] != 0
        m[f"closed_loop/{name}_per_kart_minute_model"] = ((on[:, 1:] & ~on[:, :-1]).sum() / minutes).item()
        on = true[..., c[field]] != 0
        start = (on[:, 1:] & ~on[:, :-1]) & clean[:, None]
        m[f"closed_loop/{name}_per_kart_minute_recorded_good_drivers"] = (start.sum() / clean_minutes).item()
    m["closed_loop/karts_on_course"] = on_course(races, *(pred[:, -1, :, c[a]] for a in "xyz")).float().mean().item()
    return m, played


# ---------- the long-play report ----------


def ground(races, samples=2_000_000):
    """Per CELL x CELL cell of the course and height in steps of FLOAT, the highest y of calm karts (not falling,
    rescued or hit) recorded up to there: roads that cross each have their own."""
    c = races.col
    cols = [c[n] for n in ("x", "y", "z", "falling", "rescue", "hit")]
    steps = np.array_split(races.sample_steps(samples), 64)
    k = np.concatenate([races.arr["kart"][i][..., cols].reshape(-1, 6) for i in steps])
    k = k[(k[:, 3:] == 0).all(1), :3]
    low = k.min(0) - (200, FLOAT, 200)
    x, y, z = ((k - low) / (CELL, FLOAT, CELL)).astype(int).T
    top = np.full((z.max() + 1 + int(200 / CELL), x.max() + 1 + int(200 / CELL), y.max() + 2), -np.inf, np.float32)
    np.maximum.at(top, (z, x, y), k[:, 1])
    top = np.maximum.accumulate(top, -1)
    return torch.from_numpy(top).to(races.device), torch.tensor(low, dtype=torch.float32, device=races.device)


def places(races, samples=500_000):
    """(lowest, highest) x, y, z the recordings show each item box and course object at, each (rows, 3)."""
    steps = races.sample_steps(samples)
    lo, hi = np.inf, -np.inf
    for i in np.array_split(steps, max(len(steps) // 12_800, 1)):
        p = races.arr["boxes"][i][..., 2:5]
        lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
    return torch.from_numpy(lo).to(races.device), torch.from_numpy(hi).to(races.device)


def measures(races, known, race, seconds_per_window=15):
    """A race's arrays (kart (B, T, 8, F), items, boxes) -> the report's measures of each window of time.
    known: (ground(), places())."""
    c = races.col
    (top, low), (lowest, highest) = known
    karts, items, boxes = race["kart"], race["items"], race["boxes"]
    T = karts.shape[1]
    pos = karts[..., [c["x"], c["y"], c["z"]]]
    busy = (karts[..., c["falling"]] != 0) | (karts[..., c["rescue"]] != 0)
    step = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1)
    tele = (step > TELEPORT) & ~busy[:, 1:] & ~busy[:, :-1]
    cell = (pos - low) / torch.tensor([CELL, FLOAT, CELL], device=pos.device)
    # one step of height up: a kart just under the lowest recorded there is on that ground
    shape = (top.shape[1], top.shape[2], top.shape[0])
    ix, iy, iz = (v.long().clamp(0, n - 1) for v, n in zip((cell + pos.new_tensor([0, 1, 0])).unbind(-1), shape))
    floating = (pos[..., 1] > top[iz, ix, iy] + FLOAT) & ~busy
    live = items[..., 0] > 0.5
    istep = (items[:, 1:, :, 1:4] - items[:, :-1, :, 1:4]).norm(dim=-1)
    itele = (istep > ITEM_TELEPORT) & live[:, 1:] & live[:, :-1]
    place = boxes[..., 2:5]
    astray = (place - place.clamp(lowest, highest)).norm(dim=-1) > ASTRAY
    item_boxes, objects = astray.split([races.boxes - races.spec.object_rows, races.spec.object_rows], -1)
    share = lambda x: float(x.float().mean()) if x.numel() else 0.0
    per, out = seconds_per_window * 15, []
    for a in range(0, T - 1, per):
        b = min(a + per, T - 1)
        minutes = karts.shape[0] * (b - a) / 15 / 60
        out.append(
            {
                "seconds": f"{a // 15}-{b // 15}",
                "kart teleports per kart-minute": float(tele[:, a:b].sum()) / (minutes * KARTS),
                "floating (share of kart-steps)": share(floating[:, a + 1 : b + 1]),
                "item teleports per minute": float(itele[:, a:b].sum()) / minutes,
                "items on the track (mean)": float(live[:, a + 1 : b + 1].sum(-1).float().mean()),
                "item boxes out of place (share)": share(item_boxes[:, a + 1 : b + 1]),
                "course objects out of place (share)": share(objects[:, a + 1 : b + 1]),
            }
        )
    return out


def main():
    from transition.checkpoint import load

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--checkpoint", required=True, help="the transition model's checkpoint")
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--rollouts", type=int, default=128, help="on the recorded keys")
    p.add_argument("--driven", type=int, default=64, help="driven by the bot")
    p.add_argument("--steps", type=int, default=8, help="flow steps per game step")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    horizon = args.seconds * 15
    races, model, ck = load(args.checkpoint, args.cache, args.device)
    known = ground(races), places(races)
    metrics, played, recorded = rollouts(model, races, n=args.rollouts, horizon=horizon, steps=args.steps)
    report = dict(step=ck.get("step"), **metrics, recorded=measures(races, known, recorded))
    report["model, recorded keys"] = measures(races, known, played)
    metrics, played = closed_loop(model, races, n=args.driven, horizon=horizon, steps=args.steps)
    report |= metrics
    report["model, driven by the bot"] = measures(races, known, played)
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
