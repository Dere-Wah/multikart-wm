"""Load a transition model's checkpoint with the Races that encode its inputs.

A model reads the state laid out as the cache it was trained on: the kart and box columns of its course's spec, in
that cache's meta.json (transition.data.LAYOUT), which the checkpoint keeps as "meta".
"""

from pathlib import Path

import torch

from transition.data import LAYOUT, Races
from transition.model import TransitionModel


def settings(args):
    """The model's settings from a checkpoint's training arguments."""
    return dict(
        width=args["width"],
        depth=args["depth"],
        heads=args["heads"],
        enc_depth=args["enc_depth"],
        window=args["window"],
        road_height=bool(args.get("road_height")),
        box_own=bool(args.get("object_drift")),
    )


def load(path, data, device="cuda"):
    """(races, model, checkpoint): the model of the checkpoint at `path` in eval mode on `device`, and Races over
    `data` (a cache, or a demo's race folder) with the model's normalization. Refuses data laid out otherwise than the
    model reads it."""
    device = torch.device(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    model_settings = settings(ck["args"])
    races = Races(Path(data), device, window=model_settings["window"])
    trained = ck["meta"]
    if trained["track"] != races.meta["track"] or any(trained.get(k) != races.meta.get(k) for k in LAYOUT):
        raise ValueError(f"{data} is not laid out as {path} reads it: build it with `transition.data build --meta`")
    races.load_stats(ck["stats"])
    model = TransitionModel(races.spec, races.boxes, **model_settings)
    model.load_state_dict(ck["model"])
    return races, model.to(device).eval(), ck
