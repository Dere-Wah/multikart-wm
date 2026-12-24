"""Make a course's weights folder for the demo: your trained models, and the race it starts from.

    python -m demo.model.weights --course waluigi_pinball --races RACES --transition T.pt --renderer R.pt \
        --autoencoder A.pt [--rom roms/mkds.nds] [--out demo/weights]

    demo/weights/<course>/
      transition.pt     the transition model, with the meta.json of the cache it was trained on
      renderer.pt       the kart renderer (its EMA weights and settings)
      autoencoder.pt    the renderer's autoencoder
      race/             the races of RACES (one is enough: recorder.record --races 1 --state-only), laid out as the
                        transition model reads them (transition.data build --meta), with the course's route for the bot

The models are the checkpoints of skills/train-a-course: runs/long-play, runs/renderer and runs/autoencoder.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from renderer.learned.common import slim
from transition.data import build


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--course", required=True, help="the course's name, as the race files give it (waluigi_pinball)")
    p.add_argument("--races", required=True, help="a folder of race files recorded on the course")
    p.add_argument("--transition", required=True, help="the transition model's checkpoint")
    p.add_argument("--renderer", required=True, help="the kart renderer's checkpoint")
    p.add_argument("--autoencoder", required=True, help="the autoencoder's checkpoint")
    p.add_argument("--rom", default="roms/mkds.nds")
    p.add_argument("--out", default="demo/weights", help="the folder of every course's weights")
    args = p.parse_args()

    out = Path(args.out) / args.course
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.transition, map_location="cpu", weights_only=False)
    if ck["meta"]["track"] != args.course:
        raise SystemExit(f"{args.transition} is a model of {ck['meta']['track']}, not {args.course}")
    torch.save({k: ck[k] for k in ("model", "args", "stats", "step", "meta")}, out / "transition.pt")
    slim(args.renderer, out / "renderer.pt")
    slim(args.autoencoder, out / "autoencoder.pt")
    shutil.rmtree(out / "race", ignore_errors=True)
    report = build(out / "race", [args.races], args.rom, layout=ck["meta"], workers=1)
    print(json.dumps(dict(out=str(out), **report)))


if __name__ == "__main__":
    main()
