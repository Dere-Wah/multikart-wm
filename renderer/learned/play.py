"""A trained kart renderer as a renderer.Renderer: each kart's view drawn from the states it is given.

    r = LearnedRenderer("renderer.pt", "autoencoder.pt", characters, kart_models, meta)
    r.render(state, {"view_0", "view_3"})   # {track: (192, 256, 3) uint8}

It draws the course it was trained on (the checkpoint's course.Course). `meta` is the meta.json of the transition
model's cache: it names the state's kart columns, item pool, keys and course objects, and is refused when the renderer
reads others. Its tracks are view_0 ... view_7, one per kart. The state is a renderer.RaceState plus "keys", each
kart's held key bits during the step (zeros without). The renderer keeps the karts' last HISTORY states itself, as a
race file gives them in training. Only the wanted views are drawn, in one batch, each from the same noise for the whole
race, so a picture changes only as the state does.

With compile, the entity encoder, the denoiser and the autoencoder's decoder are compiled, and a whole frame (camera,
entity tokens, every sampling step, decoding, conversion to bytes) is captured as a CUDA graph per batch size (BATCHES
and all views) on the first call, then replayed.
"""

from __future__ import annotations

from collections.abc import Collection
from itertools import pairwise

import numpy as np
import torch

from renderer.learned.autoencoder import load as load_ae
from renderer.learned.course import Course
from renderer.learned.data import collate
from renderer.learned.features import HISTORY, KARTS, KEYS, RaceArrays, step_tokens
from renderer.learned.model import KartRenderer
from transition.state.course import UP
from transition.state.fields import CHARACTERS, ITEM_TYPES, KART_MODELS

BATCHES = (1, 2, 4)  # views drawn at once: the wanted ones, padded to the next of these or to all


def flow(denoise, noise, steps):
    """Euler sampling from t = 1 (noise) to t = 0 with x-prediction, as model.sample, with the noise levels as Python
    numbers so that nothing waits on the GPU (a CUDA graph can hold it)."""
    z, x = noise, None
    ts = [1 - i / steps for i in range(steps + 1)]
    for t, t_next in pairwise(ts):
        x = denoise(z, torch.full((noise.shape[0],), t, device=noise.device))
        if t_next > 0:
            z = (1 - t_next) * x + t_next * (z - (1 - t) * x) / t
    return x


class LearnedRenderer:
    model_class = KartRenderer

    def __init__(
        self, checkpoint, autoencoder, characters, kart_models, meta, device="cuda", steps=4, compile=True, seed=0
    ):
        self.device, self.steps, self.seed = torch.device(device), steps, seed
        self.names = self._names()
        self.views = len(self.names)
        self.batches = (*(b for b in BATCHES if b < self.views), self.views)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        a = ck["args"]
        self.course = Course.from_meta(a.get("course"))
        self.course.check(meta)
        self.ae = load_ae(autoencoder, device)
        model = self.model_class(
            self.ae.latent_channels, a["width"], a["depth"], a["heads"], a["enc_depth"], a["patch"], course=self.course
        )
        self.noise_shape = (self.views, self.ae.latent_channels, model.lrows, model.lcols)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["ema"].items()})
        self.model = model.to(device).eval().requires_grad_(False)
        self.net, self.memory, self.decode = self.model.denoise, self.model.memory, self.ae.decode
        self.graphs = compile and self.device.type == "cuda"
        if self.graphs:
            self.net = torch.compile(self.net, dynamic=False)
            self.memory = torch.compile(self.memory, dynamic=False)
            self.decode = torch.compile(self.decode, dynamic=False)
        self.frames = {b: _Graphed(self._frame) if self.graphs else self._frame for b in self.batches}
        self.col = {n: i for i, n in enumerate(meta["kart_fields"])}
        self.up = [self.col[n] for n in UP] if self.course.tilt else None
        # The state's box rows: the item boxes, then the course's objects (transition.state.course.box_rows).
        self.item_boxes = meta["objects"]["item_box_rows"] if self.course.object_ids else None
        self.characters = np.array([CHARACTERS.index(n) if n in CHARACTERS else len(CHARACTERS) for n in characters])
        self.kart_models = np.clip(np.asarray(kart_models, np.int64), 0, KART_MODELS - 1)
        none = len(ITEM_TYPES)
        self.item_types = np.array([ITEM_TYPES.index(n) if n in ITEM_TYPES else none for n in meta["item_types"]])
        self.key_masks = np.array([meta["key_bits"][k] for k in KEYS], np.int64)
        self.races = 0
        self.noise = torch.empty(self.noise_shape, device=self.device)
        self.reset()

    def _names(self) -> list[str]:
        """The track of each view, in the order they are batched."""
        return [f"view_{k}" for k in range(KARTS)]

    def tracks(self) -> list[str]:
        return list(self.names)

    def reset(self) -> None:
        """Start a race over: no history, new noise."""
        self.past: list[np.ndarray] = []
        g = torch.Generator().manual_seed(self.seed * 1000 + self.races)
        self.noise.copy_(torch.randn(self.noise_shape, generator=g))
        self.races += 1

    def _frame(self, c, noise):
        """The views of the batch (B, H, W, 3) uint8 on the device."""
        cuda = self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda, cache_enabled=False):
            mem = self.memory(c, self.model.view_camera(c))
            x = self.decode(flow(lambda z, t: self.net(z, t, c, mem), noise, self.steps))
        return ((x.float().clamp(-1, 1) + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).contiguous()

    def _race(self, state):
        """The last HISTORY steps of the race, this state the newest, as a race file gives them."""
        kart = np.asarray(state["kart"], np.float32)
        past = self.past = (self.past + [kart])[-HISTORY:]
        hist = np.stack([past[0]] * (HISTORY - len(past)) + past)
        last = lambda x: np.broadcast_to(np.asarray(x, np.float32)[None], (HISTORY, *np.shape(x)))
        # The kart views show the HUD until the player's kart (driver 0) finishes, as recorded.
        hud = np.full((HISTORY, KARTS + 1), kart[0, self.col["finished"]] <= 0)
        keys = np.asarray(state.get("keys", np.zeros(KARTS)), np.int64)
        boxes = np.asarray(state["item_boxes"])
        return RaceArrays(
            kart=hist,
            items=last(state["items"]),
            boxes=last(boxes[: self.item_boxes, :5]),
            race=last(state["race"]),
            hud=hud,
            keys=np.broadcast_to(keys[None], (HISTORY, KARTS)),
            camera=None,
            key_masks=self.key_masks,
            col=self.col,
            characters=self.characters,
            kart_models=self.kart_models,
            item_types=self.item_types,
            up=hist[..., self.up] if self.course.tilt else None,
            objects=last(boxes[self.item_boxes :, 2:]) if self.course.object_ids else None,
            course=self.course,
        )

    def _tokens(self, state):
        """Every view's inputs for this state, batched on the host."""
        race = self._race(state)
        return collate([step_tokens(race, HISTORY - 1, k) for k in range(self.views)])

    def _draw(self, tokens, views):
        """The frames of `views` (indices in the batch), (len(views), H, W, 3) uint8 on the host."""
        b = next(n for n in self.batches if n >= len(views))
        rows = torch.tensor(views + [views[0]] * (b - len(views)))
        c = {k: v[rows].to(self.device, non_blocking=True) for k, v in tokens.items()}
        return self.frames[b](c, self.noise[rows.to(self.device)]).cpu().numpy()

    @torch.no_grad()
    def render(self, state, wanted: Collection[str]) -> dict[str, np.ndarray]:
        tokens = self._tokens(state)
        if self.graphs and not all(f.graph is not None for f in self.frames.values()):
            for b in self.batches:  # capture every batch size now, not when a view is first wanted
                self._draw(tokens, list(range(min(b, self.views))))
        views = [k for k, name in enumerate(self.names) if name in wanted]
        if not views:
            return {}
        frames = self._draw(tokens, views)
        return {self.names[k]: frames[i] for i, k in enumerate(views)}

    def close(self) -> None:
        pass


class _Graphed:
    """fn(c, noise) captured as a CUDA graph on its first call, then replayed: each call copies its tensors into the
    graph's own inputs, so shapes and keys stay those of the first call."""

    def __init__(self, fn):
        self.fn, self.graph = fn, None

    def __call__(self, c, noise):
        if self.graph is None:
            self.c = {k: v.clone() for k, v in c.items()}
            self.noise = noise.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):  # compiles, then settles
                    self.fn(self.c, self.noise)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.fn(self.c, self.noise)
        for k, v in c.items():
            self.c[k].copy_(v)
        self.noise.copy_(noise)
        self.graph.replay()
        return self.out
