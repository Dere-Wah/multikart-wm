"""Kart-view frames and their inputs, from a folder of race files recorded with views.

Frames are stored in gzip chunks of 64 steps x 1 view, so reading one frame decodes its whole chunk
(about 35 ms). A worker therefore reads a random chunk of a random kart view (views 0-7; the free
camera, view 8, is not a kart view) and yields PER_CHUNK random frames of it, each with its inputs
(features.step_tokens).

Held-out races: seed % 20 == 0, as for the transition model. One folder holds one course's races; what
the inputs need of the course is in its course.json (course.py).
"""

from __future__ import annotations

import random
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import torch

from renderer.learned.features import HISTORY, KARTS, RaceArrays, step_tokens

CHUNK = 64
PER_CHUNK = 8
OPEN_RACES = 32  # race files a worker keeps open


def split(folder):
    """{"train": [paths], "val": [paths]} by seed."""
    out = {"train": [], "val": []}
    for path in sorted(Path(folder).glob("race_*.h5")):
        with h5py.File(path, "r") as h:
            if "frames" not in h:
                continue
            seed = int(h.attrs["seed"])
        out["val" if seed % 20 == 0 else "train"].append(path)
    return out


class _Races:
    """Open race files, least recently used closed first."""

    def __init__(self, size=OPEN_RACES):
        self.size, self.open = size, OrderedDict()

    def get(self, path):
        if path in self.open:
            self.open.move_to_end(path)
            return self.open[path]
        h = self.open[path] = h5py.File(path, "r")
        if len(self.open) > self.size:
            self.open.popitem(last=False)[1].close()
        return h


def examples(h, course, view, steps):
    """The examples of kart view `view` at `steps` (increasing): each its frame (192, 256, 3) uint8 and its
    inputs. Only the steps they need are read: a race's whole state takes far longer than its frames."""
    a, b = steps[0], steps[-1] + 1
    first = max(0, a - HISTORY + 1)
    race = RaceArrays.read(h, course, slice(first, b))
    frames = h["frames"][a:b, view]
    return [step_tokens(race, t - first, view) | {"image": frames[t - a]} for t in steps]


class KartViews(torch.utils.data.IterableDataset):
    """An endless stream of (frame, inputs) from random chunks of random kart views of `paths`."""

    def __init__(self, paths, seed=0, course=None):
        self.paths, self.seed, self.course = list(paths), seed, course

    def read(self, races, path, steps, rng):
        """The examples of a race at `steps`, of a view drawn with rng."""
        return examples(races.get(path), self.course, rng.randrange(KARTS), steps)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        races = _Races()
        while True:
            path = rng.choice(self.paths)
            T = len(races.get(path)["kart"])
            start = rng.randrange(0, T, CHUNK)
            chunk = range(start, min(start + CHUNK, T))
            steps = sorted(rng.sample(chunk, min(PER_CHUNK, len(chunk))))
            yield from self.read(races, path, steps, rng)


def loader(dataset, batch, workers):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def fixed_set(paths, n, seed=0, course=None, views=range(KARTS), read=examples):
    """n examples spread over `paths` (random races, `views` and steps, fixed by seed), batched.
    read(h, course, view, steps) gives the examples of a race file."""
    rng = random.Random(seed)
    races = _Races(size=4)
    items = []
    for _ in range(n):
        h = races.get(rng.choice(paths))
        items += read(h, course, rng.choice(views), [rng.randrange(len(h["kart"]))])
    return collate(items)


def clip(path, view, start, steps, course=None, read=examples):
    """`steps` consecutive steps of one view of one race from `start` (for videos), batched."""
    with h5py.File(path, "r") as h:
        start = min(start, len(h["kart"]) - steps)
        return collate(read(h, course, view, range(start, start + steps)))


def collate(items):
    return {k: torch.from_numpy(np.stack([x[k] for x in items])) for k in items[0]}
