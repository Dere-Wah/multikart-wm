"""Renderers: draw views of a race from its state.

A renderer turns a race state into frames, one per track it offers. Apps (demo/) call any renderer the same way, so
one can be swapped for another:

    renderer.tracks()                 # the tracks it can draw, e.g. ["view_0", ..., "view_7"]
    renderer.render(state, wanted)    # {track: (H, W, 3) uint8} for the wanted tracks only
    renderer.reset()                  # the next state starts a new race
    renderer.close()

A state is a dict of numpy arrays: "kart" (8, len(KART_FIELDS)), "items" (n, len(ITEM_FIELDS)),
"item_boxes" (n, len(ITEM_BOX_FIELDS)) and "race" (len(RACE_FIELDS)), with the fields of
recorder.fields. render() is called once per state step, in order; a renderer that keeps its own
history (a camera, animations) follows the states it is given and draws only what is wanted.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Protocol

import numpy as np

RaceState = dict[str, np.ndarray]


class Renderer(Protocol):
    def tracks(self) -> list[str]:
        """The tracks this renderer can draw."""
        ...

    def render(self, state: RaceState, wanted: Collection[str]) -> dict[str, np.ndarray]:
        """Advance to the next state and draw the wanted tracks: {track: (H, W, 3) uint8}."""
        ...

    def reset(self) -> None:
        """Forget the states so far: the next one does not follow them."""
        ...

    def close(self) -> None:
        """Release what the renderer holds (processes, emulators)."""
        ...
