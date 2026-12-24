"""The free-camera renderer: draws the race from its state, seen from a camera it is given.

It is the kart renderer (renderer.learned.model) with the camera as an input, in the same autoencoder latent:

    race state, relative to the camera ──▶ entity tokens ──▶ entity encoder (2 blocks)
                                               ▲                  │ cross-attention, by screen position
    camera ──┬── places every entity on screen ┘                  ▼
             └── a ray per patch ──▶ 192 patch tokens ──▶ 16 blocks ──▶ latent 32x24x16 ──▶ decoder ──▶ RGB

- Entity tokens: the kart renderer's, one for each kart, item row, item box and course object, each projected through
  the given camera to its place, depth and size on the screen and whether it is in view. A kart's token also has its
  last 16 steps (features.py), so that it shows for how long the kart has been spinning or falling.
- Rays: each patch is told where in the course the eye is and which way the patch looks. The course itself is in no
  input; the network learns what is seen along a ray.
- No kart is followed: the kart renderer's camera head and followed kart's history have no counterpart here.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from renderer.free_camera.features import past_size
from renderer.learned.model import SCREEN_H, SCREEN_W, KartRenderer

EYE_WAVES = 8  # sines of the eye's place in the course: the finest has 1/128 of the course's extent as its period
RAY_WAVES = 4  # and of a direction
PLACE = 3 * (1 + 2 * EYE_WAVES)
DIRECTION = 3 * (1 + 2 * RAY_WAVES)
POSE = PLACE + 2 * DIRECTION + 2  # the eye, forward, up, tan of half the field of view, aspect


def embed(size, width):
    return nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Linear(width, width))


def waves(x, n):
    """x (..., 3) with the sines and cosines of its first n octaves, from a period of 2."""
    a = x[..., None] * (math.pi * 2.0 ** torch.arange(n, device=x.device))
    return torch.cat([x, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


def to_course(v, frame):
    """Vectors (B, N, 3) (right, up, forward) in `frame` (features.view_tokens), in the course's axes."""
    s, c = frame[:, 3, None], frame[:, 4, None]
    r, u, f = v.unbind(-1)
    return torch.stack([r * c + f * s, u, f * c - r * s], -1)


def basis(cam):
    """The camera's right, up and forward (B, 3), as project() uses them."""
    fwd = F.normalize(cam[:, 3:6] - cam[:, 0:3], dim=-1)
    right = F.normalize(torch.cross(fwd, cam[:, 6:9], dim=-1), dim=-1)
    return right, torch.cross(right, fwd, dim=-1), fwd


class FreeCameraRenderer(KartRenderer):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        del self.camera_head, self.camera_scale, self.hist_in, self.hist_step, self.cam_in
        width, course = self.width, self.course
        self.past_in = embed(past_size(course), width)
        self.pose_in = embed(POSE, width)
        self.ray_in = embed(PLACE + DIRECTION, width)
        for m in (self.past_in, self.ray_in):  # added to tokens a kart renderer has trained: from nothing
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        x0, z0, w, d = course.map_extent
        y0, height = course.height
        # The course's extent to [-1, 1], and its height range to [0, 1]: a free camera goes above it.
        self.register_buffer("place_offset", torch.tensor([x0 + w / 2, y0, z0 + d / 2]), persistent=False)
        self.register_buffer("place_scale", torch.tensor([w / 2, height, d / 2]), persistent=False)

    def view_camera(self, c):
        return c["camera"]

    def entities(self, c, cam):
        (kart, *place), item, box = super().entities(c, cam)
        return (kart + self.past_in(c["past"].flatten(2)), *place), item, box

    def rays(self, cam, frame):
        """The course's direction (B, patches, 3) each patch's centre looks in, through the camera."""
        right, up, fwd = basis(cam)
        px = (self.grid.flip(-1) + 0.5) * self.cell
        x = (px[:, 0] / SCREEN_W * 2 - 1) * (cam[:, 9] * cam[:, 10])[:, None]
        y = (1 - px[:, 1] / SCREEN_H * 2) * cam[:, 9, None]
        d = fwd[:, None] + x[..., None] * right[:, None] + y[..., None] * up[:, None]
        return to_course(F.normalize(d, dim=-1), frame)

    def memory(self, c, cam, drop=None):
        """As the kart renderer's, and the patches' rays as tokens (B, patches, W)."""
        frame = c["frame"]
        place = waves((frame[:, 0:3] - self.place_offset) / self.place_scale, EYE_WAVES)
        _, up, fwd = basis(cam)
        axes = waves(to_course(torch.stack([fwd, up], 1), frame), RAY_WAVES).flatten(1)
        camera = self.pose_in(torch.cat([place, axes, cam[:, 9:]], -1))[:, None] + self.kind.weight[5]
        rays = waves(self.rays(cam, frame), RAY_WAVES)
        rays = self.ray_in(torch.cat([place[:, None].expand(-1, rays.shape[1], -1), rays], -1))
        if drop is not None:
            rays = rays * ~drop[:, None, None]
        return *self.encode([*self.entities(c, cam), (self.clock(c),), (camera,)], drop), rays

    def denoise(self, z, t, c, memory, drop=None):
        *memory, rays = memory
        return super().denoise(z, t, c, memory, drop, patches=rays)

    def forward(self, z, t, c, drop=None):
        """(predicted clean latent,)."""
        return (self.denoise(z, t, c, self.memory(c, c["camera"], drop), drop),)
