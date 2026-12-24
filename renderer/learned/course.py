"""What the kart renderer knows about one course: its extent, its height range, its map objects and how
long its animations last.

    python -m renderer.learned.course --cache CACHE --rom roms/mkds.nds --out VIEWS/course.json

Made once per course from the transition model's cache (transition.data build), so both models see the same object
columns, and from the ROM, and written beside the races with views, where the trainer reads it. The renderer's
checkpoint keeps it (args["course"]). The default is Yoshi Falls with the default spec: no kart tilt, no course objects
and no animations. A checkpoint without a course gets it, so do not change what it means.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from transition.state.course import OBJECT_COLUMNS
from transition.state.spec import DEFAULT_MAP_EXTENT

FILE = "course.json"  # in the folder of races with views
CLOCK_PERIODS = (8, 16, 32, 64, 128, 256, 512, 1024)  # race frames
ANIMATION_PARTS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
SHORTEST = 8  # race frames: a step is 4
SAMPLE = 200_000  # steps of the cache read for the height range and the objects' scales


def _tuples(x):
    return tuple(_tuples(v) for v in x) if isinstance(x, (list, tuple)) else x


@dataclass(frozen=True)
class Course:
    track: str = "yoshi_falls"
    map_extent: tuple = DEFAULT_MAP_EXTENT  # x0, z0, width, depth
    height: tuple = (500.0, 600.0)  # course y: offset and scale
    tilt: bool = False  # the karts' up direction is an input (slopes, walls, loops)
    object_ids: tuple = ()  # the game's object id of each course object row (pinballs, flippers, ...)
    object_words: tuple = ()  # per object row, its learned record words (transition.state.course)
    word_width: int = 0  # columns kept for those words, the most any object has
    object_mean: tuple = ()  # per object row, of its counter, state and words
    object_scale: tuple = ()
    animations: tuple = ()  # race frames each of the course's texture animations lasts (recorder.animation)

    @property
    def clock_periods(self):
        """The race clock's cycles the renderer is told, in race frames. An animation shows clock % length, which
        no other cycle gives; its fractions let the renderer place a quick change within it."""
        own = {n / part for n in self.animations for part in ANIMATION_PARTS if n / part >= SHORTEST}
        return CLOCK_PERIODS + tuple(sorted(own - set(CLOCK_PERIODS)))

    @property
    def values(self):
        """The columns of an object row normalized by object_mean and object_scale."""
        return 2 + self.word_width

    @classmethod
    def from_meta(cls, d):
        """From a checkpoint's args or course.json; None is the default."""
        if d is None:
            return cls()
        return cls(**{k: _tuples(v) for k, v in d.items()})

    def to_meta(self):
        return asdict(self)

    @classmethod
    def read(cls, folder):
        """The course of a folder of races with views: its course.json, or the default without one."""
        path = Path(folder) / FILE
        return cls.from_meta(json.loads(path.read_text()) if path.exists() else None)

    @classmethod
    def from_cache(cls, cache, animations=()):
        cache = Path(cache)
        meta = json.loads((cache / "meta.json").read_text())
        if meta.get("spec") is None:
            if str(meta["track"]) != cls.track:
                raise ValueError("a cache without a course spec is Yoshi Falls'")
            return cls()
        objects = meta["objects"]
        kart, boxes = (np.load(cache / f"{n}.npy", mmap_mode="r") for n in ("kart", "boxes"))
        steps = np.unique(np.linspace(0, len(kart) - 1, min(SAMPLE, len(kart))).astype(np.int64))
        y = np.asarray(kart[steps][..., meta["kart_fields"].index("y")], np.float64)
        low, high = np.percentile(y, [0.1, 99.9])
        # A box row is present, respawn, x, y, z, then OBJECT_COLUMNS and the words.
        first = 5 + OBJECT_COLUMNS.index("counter")
        rows = np.asarray(boxes[steps][:, objects["item_box_rows"] :, first:], np.float64)
        spread = rows.std(0)
        return cls(
            track=str(meta["track"]),
            map_extent=tuple(meta["spec"]["map_extent"]),
            height=(float(low), float(max(high - low, 100.0))),
            tilt=True,
            object_ids=tuple(objects["ids"]),
            object_words=_tuples(objects["words"]),
            word_width=int(objects["width"]),
            object_mean=_tuples(rows.mean(0).tolist()),
            object_scale=_tuples(np.where(spread > 1e-6, spread, 1.0).tolist()),
            animations=tuple(animations),
        )

    def check(self, meta):
        """Refuse a transition cache (its meta.json) whose karts or objects this renderer does not read."""
        if str(meta["track"]) != self.track:
            raise ValueError(f"the renderer draws {self.track}, the transition model runs {meta['track']}")
        words = _tuples((meta.get("objects") or {}).get("words", [])) if self.object_ids else ()
        if words != self.object_words:
            raise ValueError("the renderer was trained with another cache's object columns (renderer.learned.course)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="the course's transition cache")
    p.add_argument("--rom", required=True, help="for the course's animations")
    p.add_argument("--out", type=Path, required=True, help=f"the views folder's {FILE}")
    args = p.parse_args()
    from recorder.animation import lengths

    track = json.loads((Path(args.cache) / "meta.json").read_text())["track"]
    course = Course.from_cache(args.cache, lengths(args.rom, track))
    args.out.write_text(json.dumps(course.to_meta()))
    print(json.dumps(dict(track=course.track, map_extent=course.map_extent, height=course.height, tilt=course.tilt,
                          objects=len(course.object_ids), object_words=course.word_width, animations=course.animations)))  # fmt: skip


if __name__ == "__main__":
    main()
