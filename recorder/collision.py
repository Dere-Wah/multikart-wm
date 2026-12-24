"""A course's collision map (course_collision.kcl in its ROM archive): the surfaces karts drive on and bump into.

Each triangle has a type and says whether it is a wall or a floor. It is solid from its front only, the side its
normal points to: from behind, the game lets a kart through, and the course drawn there has no back either.
"""

import struct

import numpy as np

from recorder.bot.track import read_course_file

WALL, FLOOR = 1 << 14, 1 << 15  # flags
TYPE_SHIFT, TYPES = 8, 32
INVISIBLE_WALL = 9  # a type: keeps karts on the course where nothing is drawn


def collision(data):
    """DS KCL stores an origin and four planes per prism. Reconstruct both other corners."""
    v, n, p, end = struct.unpack_from("<4I", data)
    points = np.frombuffer(data, "<i4", (n - v) // 12 * 3, v).reshape(-1, 3) / 4096
    normals = np.frombuffer(data, "<i2", (p + 16 - n) // 6 * 3, n).reshape(-1, 3) / 4096
    rows = np.frombuffer(data, "<u2", (end - p - 16) // 16 * 8, p + 16).reshape(-1, 8)
    height = rows[:, :2].copy().view("<i4") / 4096
    origin = points[rows[:, 2]]
    face, a, b, c = normals[rows[:, 3:7]].transpose(1, 0, 2)

    def vertex(edge):
        ray = np.cross(face, edge)
        div = (ray * c).sum(1, keepdims=True)
        return origin + ray * np.divide(height, div, out=np.zeros_like(height), where=abs(div) > 1e-8)

    tri = np.stack((origin, vertex(b), vertex(a)), 1)
    return dict(triangles=tri.astype("f"), normals=face.astype("f"), flags=rows[:, 7].copy())


class Surfaces:
    """The course's visible walls and floors, for casting rays at them."""

    def __init__(self, triangles, normals, flags):
        kind = (flags >> TYPE_SHIFT) % TYPES
        seen = ((flags & (WALL | FLOOR)) > 0) & (kind != INVISIBLE_WALL)
        self.a = triangles[seen, 0].astype(np.float64)
        self.ab, self.ac = (triangles[seen, i].astype(np.float64) - self.a for i in (1, 2))
        self.normals = normals[seen].astype(np.float64)

    @classmethod
    def from_rom(cls, rom_path, track):
        return cls(**collision(read_course_file(rom_path, track, "course_collision.kcl")))

    def cast(self, origin, directions):
        """The first surface along each ray (R, 3) from `origin`: its distance (R,) in lengths of the ray's
        direction (inf: none), and whether it is hit from its front (True where there is none)."""
        d = np.asarray(directions, np.float64)
        p = np.cross(d[:, None], self.ac[None])  # Moeller-Trumbore
        det = (p * self.ab).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.asarray(origin, np.float64) - self.a
            u = (p * s).sum(-1) / det
            q = np.cross(s, self.ab)
            v = d @ q.T / det
            t = (q * self.ac).sum(-1) / det
            hit = (np.abs(det) > 1e-9) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        t = np.where(hit, t, np.inf)
        first = t.argmin(1)
        distance = t[np.arange(len(d)), first]
        front = (d * self.normals[first]).sum(-1) < 0
        return distance, front | ~np.isfinite(distance)
