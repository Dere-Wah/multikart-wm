"""Free-camera frames and their inputs, from a folder of race files recorded with views.

A race has free views in two places: its own file's view 8, a camera near the road and the karts
(recorder.freecam.FreeCamera), and, where recorder.record --noclip-views recorded them, those of noclip_<seed>.h5 beside it,
a camera flying anywhere over the course. The race's state is in its own file for both.
"""

from __future__ import annotations

from pathlib import Path

import h5py

from renderer.free_camera.features import view_tokens
from renderer.learned.data import KartViews
from renderer.learned.features import HISTORY, KARTS, RaceArrays

FREE_VIEW = KARTS  # the race files' free camera


def noclip_file(race):
    """The path of the no-clip views of a race file."""
    race = Path(race)
    return race.with_name(race.name.replace("race_", "noclip_"))


def examples(h, course, view, steps, views=None):
    """The examples of free view `view` of `views` (a noclip file, or the race file itself) at `steps`
    (increasing), with the state of the race file h: as renderer.learned.data.examples."""
    views = h if views is None else views
    a, b = steps[0], steps[-1] + 1
    first = max(0, a - HISTORY + 1)
    race = RaceArrays.read(h, course, slice(first, b))
    frames, cameras = views["frames"][a:b, view], views["camera"][a:b, view]
    return [view_tokens(race, t - first, cameras[t - a]) | {"image": frames[t - a]} for t in steps]


def noclip_examples(h, course, view, steps):
    """The examples of a race file's no-clip view."""
    with h5py.File(noclip_file(h.filename), "r") as views:
        return examples(h, course, view, steps, views)


class FreeViews(KartViews):
    """An endless stream of (frame, inputs) from random chunks of the free views of `paths`. Of a race with no-clip
    views, noclip_share of the chunks are theirs."""

    def __init__(self, paths, seed=0, course=None, noclip_share=0.5):
        super().__init__(paths, seed, course)
        self.noclip = {p for p in self.paths if noclip_file(p).exists()}
        self.noclip_share = noclip_share

    def read(self, races, path, steps, rng):
        h = races.get(path)
        if path in self.noclip and rng.random() < self.noclip_share:
            views = races.get(noclip_file(path))
            return examples(h, self.course, rng.randrange(views["frames"].shape[1]), steps, views)
        return examples(h, self.course, FREE_VIEW, steps)
