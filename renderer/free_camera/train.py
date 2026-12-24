"""Fine-tune a course's trained kart renderer into its free-camera renderer (model.py), on its races with views:

    python -m renderer.free_camera.train --data VIEWS --ae runs/AUTOENCODER/checkpoint.pt \
        --init runs/RENDERER/checkpoint.pt --out runs/NAME

The trainer is the kart renderer's (renderer.learned.train): the same course file, autoencoder, flow and options.
What differs:

- Every example is a free view (data.py), drawn through its recorded camera. --noclip-share of those of a race
  with a noclip_<seed>.h5 are from there, the others from the race file's free camera.
- It starts from the EMA weights of that kart renderer (--init), all of which it goes on training.

val/* scores held-out frames of the race files' free camera; val/noclip/*, when held-out races have them, the
no-clip views. No training race has their camera paths.
"""

from __future__ import annotations

import torch

from renderer.free_camera.data import FREE_VIEW, FreeViews, examples, noclip_examples, noclip_file
from renderer.free_camera.model import FreeCameraRenderer
from renderer.learned.course import Course
from renderer.learned.data import clip, fixed_set
from renderer.learned.train import HeldOut, KartTraining, main

NEW = ("past_in.", "pose_in.", "ray_in.")  # the parameters the kart renderer does not have
DROPPED = ("camera_head.", "hist_in.", "hist_step.", "cam_in.")  # and those only it has


def load_kart_renderer(model, checkpoint, course):
    """Start `model` from a kart renderer's checkpoint of the same course."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if Course.from_meta(ck["args"].get("course")) != course:
        raise ValueError(f"{checkpoint} is a renderer of another course, or of another course.json")
    missing, unexpected = model.load_state_dict(ck["ema"], strict=False)
    wrong = [n for n in missing if not n.startswith(NEW)] + [n for n in unexpected if not n.startswith(DROPPED)]
    if wrong:
        raise ValueError(f"{checkpoint} is not a kart renderer of this shape: {wrong[:5]}")


class FreeCameraTraining(KartTraining):
    doc = __doc__
    tag = "free-camera-renderer"
    model = FreeCameraRenderer

    def options(self, p):
        p.add_argument("--init", required=True, help="the checkpoint of the course's kart renderer")
        p.add_argument("--noclip-share", type=float, default=0.5, help="of a race with no-clip views, their share")

    def start(self, model, args, course):
        load_kart_renderer(model, args.init, course)

    def dataset(self, paths, seed, course, args):
        data = FreeViews(paths, seed, course, args.noclip_share)
        print(f"{len(data.noclip)} of {len(paths)} training races have no-clip views", flush=True)
        return data

    def held_out(self, paths, course, args):
        def views(paths, view, read):
            frames = fixed_set(paths, args.eval_frames, args.seed, course, [view], read)
            return HeldOut(frames, clip(paths[0], view, 600, args.clip_steps, course, read), chase=False)

        out = {"": views(paths, FREE_VIEW, examples)}
        noclip = [p for p in paths if noclip_file(p).exists()]
        return out | ({"noclip": views(noclip, 0, noclip_examples)} if noclip else {})

    def forward(self, net, zt, t, b, drop, step, args):
        return net(zt, t, b, drop=drop)

    def losses(self, model, out, b, args):
        return {}


if __name__ == "__main__":
    main(FreeCameraTraining())
