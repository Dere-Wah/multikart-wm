"""A trained free-camera renderer as a renderer.Renderer: the race seen from the cameras it is given.

    r = FreeCameraPlayer("free-camera.pt", "autoencoder.pt", characters, kart_models, meta, cameras=2)
    state["cameras"] = np.stack([pose(eye, target), pose(eye2, target2)])   # features.pose, course coordinates
    r.render(state, {"free_0", "free_1"})   # {track: (192, 256, 3) uint8}

Its tracks are free_0 ... free_{cameras - 1}. The cameras come with every state, so they can move at every step. The
rest is the kart renderer's (renderer.learned.play.LearnedRenderer).
"""

from __future__ import annotations

import numpy as np

from renderer.free_camera.features import view_tokens
from renderer.free_camera.model import FreeCameraRenderer
from renderer.learned.data import collate
from renderer.learned.features import CAMERA, HISTORY
from renderer.learned.play import LearnedRenderer


class FreeCameraPlayer(LearnedRenderer):
    model_class = FreeCameraRenderer

    def __init__(self, *args, cameras=1, **kw):
        self.cameras = cameras
        super().__init__(*args, **kw)

    def _names(self):
        return [f"free_{i}" for i in range(self.cameras)]

    def _tokens(self, state):
        cameras = np.asarray(state["cameras"], np.float32)
        if cameras.shape != (self.cameras, CAMERA):
            raise ValueError(f"state['cameras'] is {cameras.shape}, not {(self.cameras, CAMERA)}")
        race = self._race(state)
        return collate([view_tokens(race, HISTORY - 1, camera) for camera in cameras])
