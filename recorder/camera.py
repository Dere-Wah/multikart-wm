"""The race camera: its pose each frame, and projecting world points to the top screen."""

import numpy as np
from desmume.mkds import mkds

CAMERA_FIELDS = (
    "eye_x",
    "eye_y",
    "eye_z",
    "target_x",
    "target_y",
    "target_z",
    "up_x",
    "up_y",
    "up_z",
    "tan_half_fov",
    "aspect",
)


def read_camera(e):
    """(11,) CAMERA_FIELDS of the current camera. The look-at fields are stored at 1/16 scale."""
    c = e.struct(mkds.struct_camera_t, e.u32(mkds.CAMERA_PTR_ADDR))

    def vec(v, scale=1.0):
        return [v.x.val / 4096 * scale, v.y.val / 4096 * scale, v.z.val / 4096 * scale]

    return np.array(
        [
            *vec(c.lookAtPosition, 16),
            *vec(c.lookAtTarget, 16),
            *vec(c.up),
            (c.fovSin.val / 4096) / (c.fovCos.val / 4096),
            c.aspectRatio.val / 4096,
        ],
        np.float32,
    )


def project(cam, points, width=256, height=192):
    """World points (N, 3) -> top-screen pixels (N, 2) and depth (N,) through a CAMERA_FIELDS row.
    Points with depth <= 0 are behind the camera."""
    eye, target, up = cam[0:3], cam[3:6], cam[6:9]
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    v = np.asarray(points, np.float64) - eye
    x, y, z = v @ right, v @ true_up, v @ fwd
    tan, aspect = cam[9], cam[10]
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = (1 + x / (z * tan * aspect)) / 2 * width
        sy = (1 - y / (z * tan)) / 2 * height
    return np.stack([sx, sy], axis=1), z
