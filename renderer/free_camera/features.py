"""The free-camera renderer's inputs: one step of the race, seen from a camera.

The race is described as for the kart renderer (renderer.learned.features): every kart, item, item box and course
object, the clock and the karts' keys, with every position, heading and motion relative to the camera. The frame has
its origin at the eye, forward where the camera looks along the ground, and the course's up. No kart is followed.

    tokens = view_tokens(race, t, camera)   # camera (CAMERA,) in course coordinates, as pose() makes one
"""

from __future__ import annotations

import numpy as np

from renderer.learned.features import HISTORY, SPEED, RaceArrays, camera_in_frame, step_tokens
from transition.state.course import UP

# The game's own field of view, except during a boost, and its aspect (data/collect.py records them per frame).
TAN_HALF_FOV = 0.58075
ASPECT = 1.33325

PAST_NUMERIC = 11  # per kart and step; and its up direction on a course with tilt
PAST_DIST = 100.0  # game units, for how far a kart has come in the last HISTORY steps
PAST_LIMIT = 5.0  # in PAST_DIST: Lakitu carries a kart further than it can drive


def pose(eye, target, up=(0.0, 1.0, 0.0), tan_half_fov=TAN_HALF_FOV, aspect=ASPECT):
    """A camera (CAMERA,) at `eye` looking at `target`, both in course coordinates (game units)."""
    return np.array([*eye, *target, *up, tan_half_fov, aspect], np.float32)


def _turned(v, heading):
    """Course vectors (..., 3) as (right, up, forward) of a frame with this heading."""
    s, c = np.sin(heading), np.cos(heading)
    return np.stack([v[..., 0] * c - v[..., 2] * s, v[..., 1], v[..., 0] * s + v[..., 2] * c], -1)


def _past(race, t, heading):
    """(8, HISTORY, PAST_NUMERIC and the up direction): each kart's last steps, oldest first. A state such as a
    spin-out is in the race's step only as going on; these show for how long."""
    col = race.col
    k = race.kart[np.clip(np.arange(t - HISTORY + 1, t + 1), 0, None)]
    pos = k[..., [col["x"], col["y"], col["z"]]]
    turn = 2 * np.arctan2(k[..., col["qy"]], k[..., col["qw"]]) - heading
    on = lambda n: (k[..., col[n]] != 0).astype(np.float32)
    parts = [
        np.clip(_turned(pos - pos[-1:], heading) / PAST_DIST, -PAST_LIMIT, PAST_LIMIT),
        np.stack(
            [
                np.sin(turn),
                np.cos(turn),
                k[..., col["speed"]] / SPEED,
                k[..., col["drift"]],
                on("falling"),
                on("rescue"),
                on("hit"),
                k[..., col["scale_y"]],
            ],
            -1,
        ),
    ]
    if race.up is not None:
        parts.append(_turned(race.up[np.clip(np.arange(t - HISTORY + 1, t + 1), 0, None)], heading))
    return np.concatenate(parts, -1).transpose(1, 0, 2).astype(np.float32)


def past_size(course):
    return HISTORY * (PAST_NUMERIC + (len(UP) if course.tilt else 0))


def view_tokens(race: RaceArrays, t: int, camera) -> dict[str, np.ndarray]:
    """The inputs of step t seen from `camera`: step_tokens', and
    camera  the camera in the frame, so its eye is the origin
    frame   the frame in the course: its origin (game units), the sine and cosine of its heading
    past    each kart's last steps"""
    origin = camera[0:3]
    heading = np.arctan2(camera[3] - camera[0], camera[5] - camera[2])
    out = step_tokens(race, t, None, (origin, heading))
    out["camera"] = camera_in_frame(camera, origin, heading)
    out["frame"] = np.array([*origin, np.sin(heading), np.cos(heading)], np.float32)
    out["past"] = _past(race, t, heading)
    return out
