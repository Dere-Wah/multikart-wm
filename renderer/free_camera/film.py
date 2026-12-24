"""Film a recorded race with a trained free-camera renderer, from its recorded state alone:

    python -m renderer.free_camera.film --checkpoint RUN/checkpoint.pt --ae AE/checkpoint.pt \
        --race race_100000.h5 --out film.mp4 [--start 600 --seconds 20 --steps 8]

By default through the race's own free camera, beside the recorded frames; with --noclip, through its no-clip camera
(noclip_<seed>.h5 beside the race file), also beside the recorded frames. With --orbit KART, from a camera
circling that kart (--distance, --height in game units, --turn in degrees per second), which nothing recorded:
it shows how the renderer does away from the cameras it was trained on.
"""

from __future__ import annotations

import argparse

import h5py
import imageio_ffmpeg
import numpy as np
import torch

from renderer.free_camera.data import FREE_VIEW, noclip_file
from renderer.free_camera.features import pose, view_tokens
from renderer.free_camera.model import FreeCameraRenderer
from renderer.learned.autoencoder import load as load_ae
from renderer.learned.common import to_uint8
from renderer.learned.course import Course
from renderer.learned.data import collate
from renderer.learned.features import HISTORY, RaceArrays, kart_frame
from renderer.learned.model import sample

FPS = 15


def orbit(race, kart, distance, height, turn):
    """A camera (T, CAMERA) circling a kart at `turn` radians per step, starting behind it."""
    first = kart_frame(race, 0, kart)[1] + np.pi
    out = []
    for t in range(len(race)):
        at, a = kart_frame(race, t, kart)[0], first + turn * t
        out.append(pose(at + np.array([np.sin(a) * distance, height, np.cos(a) * distance]), at))
    return np.stack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ae", required=True)
    p.add_argument("--race", required=True, help="a race file, held out (seed % 20 == 0) to be fair")
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=int, default=600, help="race step")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--steps", type=int, default=8, help="sampling steps")
    path = p.add_mutually_exclusive_group()
    path.add_argument("--noclip", action="store_true")
    path.add_argument("--orbit", type=int, metavar="KART")
    p.add_argument("--distance", type=float, default=150)
    p.add_argument("--height", type=float, default=60)
    p.add_argument("--turn", type=float, default=30)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a, course = ck["args"], Course.from_meta(ck["args"]["course"])
    ae = load_ae(args.ae, args.device)
    model = FreeCameraRenderer(
        ae.latent_channels, a["width"], a["depth"], a["heads"], a["enc_depth"], a["patch"], course=course
    )
    model.load_state_dict(ck["ema"])
    model = model.to(args.device).eval()

    with h5py.File(args.race) as h:
        begin = max(0, args.start - HISTORY)
        end = min(args.start + round(args.seconds * FPS), len(h["kart"]))
        race = RaceArrays.read(h, course, slice(begin, end))
        recorded = None
        if args.orbit is not None:
            cameras = orbit(race, args.orbit, args.distance, args.height, np.radians(args.turn) / FPS)
            cameras = cameras[args.start - begin :]
        else:
            with h5py.File(noclip_file(args.race) if args.noclip else args.race) as views:
                view = 0 if args.noclip else FREE_VIEW
                recorded, cameras = (views[k][args.start : end, view] for k in ("frames", "camera"))

    n = end - args.start
    noise = torch.randn(1, ae.latent_channels, model.lrows, model.lcols, device=args.device)
    size = (256 * (1 if recorded is None else 2), 192)
    video = imageio_ffmpeg.write_frames(args.out, size, fps=FPS, macro_block_size=1, quality=8)
    video.send(None)
    for i in range(0, n, 32):
        steps = range(i, min(i + 32, n))
        c = collate([view_tokens(race, args.start - begin + t, cameras[t]) for t in steps])
        c = {k: v.to(args.device) for k, v in c.items()}
        cuda = args.device.startswith("cuda")
        with torch.no_grad(), torch.autocast(args.device.split(":")[0], dtype=torch.bfloat16, enabled=cuda):
            x = ae.decode(sample(model, c, args.steps, noise.expand(len(steps), -1, -1, -1)).float())
        drawn = to_uint8(x.float().clamp(-1, 1))
        for t, frame in zip(steps, drawn, strict=True):
            video.send(np.ascontiguousarray(frame if recorded is None else np.concatenate([recorded[t], frame], 1)))
    video.close()
    print(f"{args.out}: {n} steps" + ("" if recorded is None else ", recorded | drawn"))


if __name__ == "__main__":
    main()
