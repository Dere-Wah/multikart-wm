"""Check a course's cache before training on it, on the CPU: what its spec holds, and that a small model trains on it
with everything that keeps long play in place, resamples its history and plays a race step by step.

    python -m transition.check --cache CACHE

Prints one JSON report and exits non-zero when a check fails. Question an object you know moves that is missing from
object_ids, and one in objects_that_travel that should stay in place: only what stays in place is trained to go back
there.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from transition.data import Races
from transition.model import Cache, TransitionModel, losses
from transition.state.fields import BOX_POSITION
from transition.train import resampled_batch


def spec_report(meta):
    """What the course's spec adds, from its meta.json."""
    spec = meta.get("spec")
    if spec is None:
        return dict(spec="the default fields (transition.state.fields)")
    objects = meta["objects"]
    kinds = {}
    for cols in objects["words"]:
        for c in cols:
            kinds[c[1]] = kinds.get(c[1], 0) + 1
    return dict(
        track=str(meta["track"]),
        laps=meta.get("laps"),
        races=meta.get("races"),
        kart_columns=len(meta["kart_fields"]),
        state_bits=[n for n in meta["kart_fields"] if ":" in n],
        floor_classes=dict(spec["categorical"])["floor"],
        item_boxes=objects["item_box_rows"],
        objects=len(objects["ids"]),
        object_ids=sorted(set(objects["ids"])),
        object_word_columns=kinds,
        map_extent=[round(x) for x in spec["map_extent"]],
    )


def model_check(cache, steps=6, window=8):
    """A small model: training steps, a resampled batch, a race played step by step."""
    r = Races(cache, torch.device("cpu"), window, forcing=0.5, height_drift=80.0, object_drift=0.3)
    for split in (r.windows, r.starts):  # a cache of validation races only
        if len(split["train"]) == 0:
            split["train"] = split["val"]
    r.fit_stats(samples=4000)
    r.fit_roads(samples=200_000)
    r.fit_box_own(samples=50_000)
    r.own_restarts()
    m = TransitionModel(r.spec, r.boxes, 64, 2, 4, enc_depth=2, window=window, road_height=True, box_own=True)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    rng = np.random.default_rng(0)
    train_losses = []
    for _ in range(steps):
        inp, tgt = r.batch("train", 2, rng)
        L = losses(m, inp, tgt)
        opt.zero_grad()
        L["total"].backward()
        opt.step()
        train_losses.append(round(L["total"].item(), 3))
    inp, tgt, _ = resampled_batch(r, m, r.sequences("train", 2, rng), rng, 0.03, steps=2)
    resampled = losses(m, inp, tgt)["total"].item()
    m.eval()
    w = r.windows["val"] if len(r.windows["val"]) else r.windows["train"]
    idx = np.sort(w[:1])
    hist = idx[:, None] + np.arange(-r.reach, 1)
    hk, hi, hb = (r.take(n, hist) for n in ("kart", "items", "boxes"))
    race, keys = r.take("race", idx), r.take("keys", hist).long()
    chars, models = r.characters[r.race_of(idx)], r.kart_models[r.race_of(idx)]
    cache_ = Cache(window)
    with torch.no_grad():
        for step in range(5):
            x = r.encode_history(hk, hi, hb, race, keys, chars, models)
            if step == 0:
                m.prime(x, cache_)
            nk, ni, nb, race = r.next_state(hk[:, -1], hi[:, -1], hb[:, -1], race, m.play(x, cache_, 2))
            hk, hi, hb = (torch.cat([h[:, 1:], n[:, None]], 1) for h, n in ((hk, nk), (hi, ni), (hb, nb)))
            keys = torch.cat([keys[:, 1:], keys[:, -1:]], 1)
    finite = bool(torch.isfinite(nk).all() and torch.isfinite(nb).all())
    ok = finite and all(np.isfinite(train_losses)) and bool(np.isfinite(resampled))
    stays = r.stays()[:, list(BOX_POSITION)].all(-1).tolist()
    first = r.boxes - r.spec.object_rows
    ids = r.meta["objects"]["ids"] if r.spec.object_rows else []
    return ok, dict(
        train_losses=train_losses,
        resampled_loss=round(resampled, 3),
        rollout_finite=finite,
        item_boxes_in_place=sum(stays[:first]),
        objects_that_travel=sorted({i for i, s in zip(ids, stays[first:], strict=True) if not s}),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    args = p.parse_args()
    meta = json.loads((Path(args.cache) / "meta.json").read_text())
    ok, report = model_check(args.cache)
    report = dict(spec=spec_report(meta), model=report, ok=ok)
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
