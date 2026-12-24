"""The kart renderer's inputs: one step of the race, seen from the kart a view follows.

Every position is given relative to the followed kart, in its own frame (right, up, forward, divided
by DIST), so that where something appears on screen is a function of its features, not of the
course. The followed kart also comes with its last HISTORY steps in course coordinates: where on
the course the view is, and the recent motion the chase camera lags behind. No camera is an input;
the chase camera is learned. What depends on the course (its extent and height range, the karts' tilt,
its map objects) comes from course.Course.

    tokens = step_tokens(race, t, view)   # race: RaceArrays of one race file

All arrays are float32 or int64 numpy arrays with fixed shapes, ready to batch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from renderer.learned.course import CLOCK_PERIODS, Course
from transition.state.course import UP, box_rows
from transition.state.fields import CHARACTERS, ITEM_TYPES, KART_MODELS

KARTS = 8
ITEM_SLOTS = 75
HISTORY = 16  # the followed kart's steps, its current one included: about 1 s at 15 steps/s
DIST = 1000.0  # game units, for positions relative to the followed kart
SPEED = 10.0  # game units per frame
TIMER = 120.0  # frames, for the item effect timers
ITEMS = 20  # held and trailing item config ids are below this (19: none)
HITS = 8
FLOORS = 32  # floor types, taken modulo this
ITEM_TYPE_NONE = len(ITEM_TYPES)

TIMERS = ("boost", "mushroom", "star", "shrink", "ink", "boo", "bullet")
KEYS = ("A", "B", "LEFT", "RIGHT", "R", "L")  # the keys a player can hold
CAMERA = 11  # eye, look-at target, up, tan of half the field of view, aspect (recorder.camera.CAMERA_FIELDS)
KART_NUMERIC = 34
HISTORY_NUMERIC = 15
ITEM_NUMERIC = 8
BOX_NUMERIC = 6
GLOBAL_NUMERIC = 2 * len(CLOCK_PERIODS) + 4  # and two more per cycle of the course's own (Course.clock_periods)
TILT = len(UP)  # more kart and history features on a course with tilt
OBJECT_NUMERIC = 9  # position, distance, velocity, heading; then the course's own columns (Course.values)
KART_CATEGORIES = (len(CHARACTERS) + 1, KART_MODELS, ITEMS, ITEMS, HITS, FLOORS)


@dataclass
class RaceArrays:
    """The arrays of one race the renderer reads, whole, and the column of each kart field."""

    kart: np.ndarray  # (T, 8, F)
    items: np.ndarray  # (T, 75, 7)
    boxes: np.ndarray  # (T, B, 5)
    race: np.ndarray  # (T, 3)
    hud: np.ndarray  # (T, 9) bool
    keys: np.ndarray  # (T, 8) key bits held during the step
    camera: np.ndarray | None  # (T, 9, CAMERA): each view's camera (races with views)
    key_masks: np.ndarray  # (len(KEYS),) the bit of each of KEYS
    col: dict
    characters: np.ndarray  # (8,) index in CHARACTERS
    kart_models: np.ndarray  # (8,)
    item_types: np.ndarray  # (75,) index in ITEM_TYPES
    up: np.ndarray | None = None  # (T, 8, 3) each kart's up direction (a course with tilt)
    objects: np.ndarray | None = None  # (T, O, 3 + object columns) course objects: x, y, z, then theirs
    course: Course = field(default_factory=Course)

    @classmethod
    def read(cls, h, course=None, steps=slice(None)):
        """Steps `steps` of an open race file (h5py.File) of `course` (the default: Yoshi Falls')."""
        course = course or Course()
        a = h.attrs
        if str(a.get("track", course.track)) != course.track:
            raise ValueError(f"{h.filename} is a race on {a['track']}, not {course.track}")
        names = json.loads(a["characters"])
        types = json.loads(a["item_types"])
        part = {k: h[k][steps] for k in ("kart", "items", "item_boxes", "race", "hud_shown", "keys")}
        if course.object_ids:
            part["objects"] = h["objects"][steps]
        boxes = part["item_boxes"]
        return cls(
            kart=part["kart"],
            items=part["items"],
            boxes=boxes,
            race=part["race"],
            hud=part["hud_shown"],
            keys=part["keys"],
            camera=h["camera"][steps] if "camera" in h else None,
            key_masks=np.array([json.loads(a["key_bits"])[k] for k in KEYS], np.int64),
            col={n: i for i, n in enumerate(json.loads(a["kart_fields"]))},
            characters=np.array([CHARACTERS.index(n) if n in CHARACTERS else len(CHARACTERS) for n in names]),
            kart_models=np.clip(np.asarray(json.loads(a["kart_models"]), np.int64), 0, KART_MODELS - 1),
            item_types=np.array([ITEM_TYPES.index(n) if n in ITEM_TYPES else ITEM_TYPE_NONE for n in types]),
            up=h["kart_extra"][steps] if course.tilt else None,
            objects=box_rows(part, course.object_words, course.word_width)[:, boxes.shape[1] :, 2:]
            if course.object_ids
            else None,
            course=course,
        )

    def __len__(self):
        return len(self.kart)


def _heading(kart, col):
    return 2 * np.arctan2(kart[..., col["qy"]], kart[..., col["qw"]])


def _ego(points, origin, theta):
    """Points (..., 3) in the frame of a kart at origin (3,) facing theta: (right, up, forward) / DIST."""
    d = (points - origin) / DIST
    s, c = np.sin(theta), np.cos(theta)
    return np.stack([d[..., 0] * c - d[..., 2] * s, d[..., 1], d[..., 0] * s + d[..., 2] * c], -1)


def _ego_velocity(v, theta):
    s, c = np.sin(theta), np.cos(theta)
    return np.stack([v[..., 0] * c - v[..., 2] * s, v[..., 1], v[..., 0] * s + v[..., 2] * c], -1) / SPEED


def _object_tokens(race, ob, origin, th):
    """The course objects' inputs: where each is, how it moves and turns, its counter, state and words."""
    course = race.course
    rel = _ego(ob[:, 0:3], origin, th)
    turn = np.arctan2(ob[:, 6], ob[:, 7]) - th
    own = (ob[:, 8:] - np.asarray(course.object_mean)) / np.asarray(course.object_scale)
    num = [
        rel,
        np.linalg.norm(rel, axis=-1, keepdims=True),
        _ego_velocity(ob[:, 3:6], th),
        np.stack([np.sin(turn), np.cos(turn)], -1),
        np.clip(own, -5, 5),
    ]
    return dict(object_num=np.concatenate(num, -1).astype(np.float32), object_pos=rel.astype(np.float32))


def kart_frame(race: RaceArrays, t: int, kart: int):
    """The frame a kart's view is described in: its position (3,) and its heading."""
    k = race.kart[t, kart]
    return k[[race.col["x"], race.col["y"], race.col["z"]]], _heading(k, race.col)


def _history(race, t, kart):
    """The last HISTORY steps of a kart in course coordinates."""
    col = race.col
    steps = np.clip(np.arange(t - HISTORY + 1, t + 1), 0, None)
    hk = race.kart[steps, kart]
    x0, z0, w, d = race.course.map_extent
    y0, height = race.course.height
    hth = _heading(hk, col)
    return np.stack(
        [
            (hk[:, col["x"]] - x0) / w * 2 - 1,
            (hk[:, col["y"]] - y0) / height,
            (hk[:, col["z"]] - z0) / d * 2 - 1,
            np.sin(hth),
            np.cos(hth),
            hk[:, col["vx"]] / SPEED,
            hk[:, col["vy"]] / SPEED,
            hk[:, col["vz"]] / SPEED,
            hk[:, col["speed"]] / SPEED,
            hk[:, col["drift"]],
            (hk[:, col["falling"]] != 0).astype(np.float32),
            (hk[:, col["rescue"]] != 0).astype(np.float32),
            (hk[:, col["hit"]] != 0).astype(np.float32),
            hk[:, col["scale_y"]],
            np.arange(HISTORY - 1, -1, -1) / (HISTORY - 1),  # age: 1 the oldest, 0 now
            *([] if race.up is None else race.up[steps, kart].T),
        ],
        -1,
    ).astype(np.float32)


def camera_in_frame(cam, origin, th):
    """A camera (CAMERA,) of a race file in the frame of origin (3,) and heading th."""
    return np.concatenate(
        [_ego(cam[0:3], origin, th), _ego(cam[3:6], origin, th), _ego_velocity(cam[6:9], th) * SPEED, cam[9:11]]
    ).astype(np.float32)


def step_tokens(race: RaceArrays, t: int, view: int | None, frame=None) -> dict[str, np.ndarray]:
    """The inputs for step t of the view following kart `view` (0-7), in that kart's frame. With None the view
    follows no kart: the race is described in `frame` (origin (3,), heading), without a followed kart, its
    history, a HUD or a camera."""
    col, k = race.col, race.kart[t]
    pos = k[:, [col["x"], col["y"], col["z"]]]
    theta = _heading(k, col)
    origin, th = kart_frame(race, t, view) if frame is None else frame

    rel = _ego(pos, origin, th)
    vel = _ego_velocity(k[:, [col["vx"], col["vy"], col["vz"]]], th)
    dh = theta - th
    f = lambda n: k[:, col[n]]
    kart_num = np.concatenate(
        [
            rel,
            np.linalg.norm(rel, axis=-1, keepdims=True),
            np.stack([np.sin(dh), np.cos(dh)], -1),
            vel,
            (f("speed") / SPEED)[:, None],
            k[:, [col["scale_x"], col["scale_y"], col["scale_z"]]],
            np.stack(
                [
                    f("lap_progress"),
                    f("race_progress") / 3,
                    f("place") / 8,
                    f("lap") / 4,
                    (f("finished") > 0).astype(np.float32),
                    f("time_ms") / 2e5,
                ],
                -1,
            ),
            np.clip(k[:, [col[n] for n in TIMERS]] / TIMER, 0, 5),
            np.stack(
                [
                    f("drift"),
                    f("drift_swings") / 4,
                    f("item_count") / 3,
                    f("roulette") / 2,
                    f("dragged_count") / 3,
                    (f("falling") != 0).astype(np.float32),
                    (f("rescue") != 0).astype(np.float32),
                ],
                -1,
            ),
            *([] if race.up is None else [_ego_velocity(race.up[t], th) * SPEED]),
            (np.arange(KARTS) == (-1 if view is None else view)).astype(np.float32)[
                :, None
            ],  # last: the model finds the followed kart by it
        ],
        -1,
    ).astype(np.float32)
    kart_cat = np.stack(
        [
            race.characters,
            race.kart_models,
            np.clip(f("item"), 0, ITEMS - 1).astype(np.int64),
            np.clip(f("dragged"), 0, ITEMS - 1).astype(np.int64),
            np.clip(f("hit"), 0, HITS - 1).astype(np.int64),
            f("floor").astype(np.int64) % FLOORS,
        ],
        -1,
    ).astype(np.int64)

    it = race.items[t]
    active = it[:, 0] > 0.5
    irel = _ego(it[:, 1:4], origin, th)
    item_num = np.concatenate(
        [it[:, :1], irel, np.linalg.norm(irel, axis=-1, keepdims=True), _ego_velocity(it[:, 4:7], th)], -1
    ).astype(np.float32)

    bx = race.boxes[t]
    brel = _ego(bx[:, 2:5], origin, th)
    box_num = np.concatenate(
        [bx[:, :1], bx[:, 1:2] / 128, brel, np.linalg.norm(brel, axis=-1, keepdims=True)], -1
    ).astype(np.float32)

    frame, phase, finished = race.race[t]
    angles = 2 * np.pi * frame / np.asarray(race.course.clock_periods, np.float64)
    glob_num = np.concatenate(
        [
            np.sin(angles),
            np.cos(angles),
            [frame / 6000, phase, finished / 8, 0.0 if view is None else float(race.hud[t, view])],
        ]
    ).astype(np.float32)

    out = dict(
        kart_num=kart_num,
        kart_cat=kart_cat,
        kart_pos=rel.astype(np.float32),
        item_num=np.where(active[:, None], item_num, 0).astype(np.float32),
        item_type=race.item_types.astype(np.int64),
        item_pos=np.where(active[:, None], irel, 0).astype(np.float32),
        item_mask=active,
        box_num=box_num,
        box_pos=brel.astype(np.float32),
        glob_num=glob_num,
        kart_keys=((race.keys[t].astype(np.int64)[:, None] & race.key_masks) > 0).astype(np.float32),
    )
    if race.objects is not None:
        out |= _object_tokens(race, race.objects[t], origin, th)
    if view is not None:
        out["hist_num"] = _history(race, t, view)
        if race.camera is not None:
            out["camera"] = camera_in_frame(race.camera[t, view], origin, th)
    return out
