"""One race run by the world model: the transition model steps it, the kart renderer draws it.

    race = Race(Path("demo/weights/waluigi_pinball"))
    frame = race.draw(kart=3)               # (192, 256, 3) uint8, that kart's view of the current state
    race.step({3: {"A", "RIGHT"}})          # one step (4 game frames): kart 3 held A and RIGHT, the bot drove the rest
    race.reset()                            # back to the grid

The race state is what the transition model predicts and nothing else: the renderer draws it, it never corrects it.
Every kart nobody holds is driven by the bot the races were recorded with (Style.clean). A race starts from the
recorded race in the weights folder (weights.py), at the step its countdown ends.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from renderer.learned.play import LearnedRenderer
from transition.checkpoint import load
from transition.model import Cache, GraphedPlay
from transition.state.fields import CHARACTERS, KARTS

STEPS_PER_SECOND = 15
RACING = 1  # race phase once the countdown is over
NO_ITEM = 19
BOT_KEYS = {"up": "A", "down": "B", "left": "LEFT", "right": "RIGHT", "drift": "R", "item": "L"}
PLAYER_KEYS = ("A", "B", "LEFT", "RIGHT", "R", "L")
# The race fields (frame, phase, finished) the grid is drawn with before a race starts. With the recorded ones, which
# say the race is on, the renderer draws the game's START banner over the karts on the grid; with these, the grid.
GRID_RACE = (0.0, 0.0, 0.0)
ITEMS = {
    0: "green shell",
    1: "red shell",
    2: "banana",
    3: "fake item box",
    4: "mushroom",
    5: "triple mushroom",
    6: "bob-omb",
    7: "blue shell",
    8: "lightning",
    9: "triple green shells",
    10: "triple bananas",
    11: "triple red shells",
    12: "star",
    13: "golden mushroom",
    14: "bullet bill",
    15: "blooper",
    16: "boo",
}


class Race:
    def __init__(self, folder, device="cuda", compile=True, flow_steps=4, renderer_steps=4, seed=0):
        """folder: a course's weights folder (weights.py). flow_steps: the transition model's sampling steps (4 is
        about as good as 8); renderer_steps: the renderer's (1 is its regression output)."""
        from recorder.bot.track import Track

        folder = Path(folder)
        self.device, self.flow_steps = torch.device(device), flow_steps
        self.races, self.model, _ = load(folder / "transition.pt", folder / "race", device)
        races = self.races
        self.track = Track.load(races.track_file)
        self.col = races.col
        self.chars, self.models = races.characters[:1], races.kart_models[:1]
        phases = races.arr["race"][races.offsets[0] : races.offsets[1], 1]
        self.start = int(np.flatnonzero(phases == RACING)[0])
        self.key_bits = races.meta["key_bits"]
        self.renderer = LearnedRenderer(
            folder / "renderer.pt",
            folder / "autoencoder.pt",
            self.character_names(),
            races.kart_models[0].cpu().numpy(),
            races.meta,
            device=device,
            steps=renderer_steps,
            compile=compile,
            seed=seed,
        )
        self.rng = np.random.default_rng(seed)
        self._grid()
        self.player = None
        if compile and self.device.type == "cuda":
            self.player = GraphedPlay(self.model, self.grid_cache, flow_steps, compile=True)
        self.reset()
        for _ in range(3):  # compile and capture now, not while a player waits
            self.draw(0)
            self.step({})
        self.reset()

    def character_names(self):
        """Each kart's character (CHAR_MARIO, ...), kart 0 first."""
        return [CHARACTERS[i] for i in self.races.characters[0].tolist()]

    def _grid(self):
        """The start of every race: the recorded race's history up to its first racing step, and the model's cache of
        that history, primed once. Before the recording starts the karts wait on the grid, so a history reaching
        further back than the recording repeats its first step."""
        races, start = self.races, self.start
        hist = np.clip(np.arange(start - races.reach, start + 1), 0, None)[None]
        self.grid = dict(
            kart=races.take("kart", hist),
            items=races.take("items", hist),
            boxes=races.take("boxes", hist),
            race=races.take("race", np.array([start])),
            keys=races.take("keys", hist[:, :-1]).long(),  # the keys held after each history step but the last
        )
        g = self.grid
        inp = races.encode_history(
            g["kart"], g["items"], g["boxes"], g["race"], torch.cat([g["keys"], torch.zeros_like(g["keys"][:, :1])], 1),
            self.chars, self.models,
        )  # fmt: skip
        self.grid_cache = Cache(self.model.window)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            self.model.prime(inp, self.grid_cache)

    def reset(self):
        """Back to the grid, with new bots."""
        from recorder.bot.driver import Driver, Style

        self.now = {name: value.clone() for name, value in self.grid.items()}
        self.cache = Cache(self.model.window)
        self.cache.layers = [(k.clone(), v.clone()) for k, v in self.grid_cache.layers]
        self.cache.steps = self.grid_cache.steps
        if self.player is not None:
            self.player.load(self.grid_cache)
        self.steps, self.host = 0, None
        game = int(self.rng.integers(1 << 31))
        self.drivers = [
            Driver(self.track, Style.clean(np.random.default_rng([game, k]), items=True),
                   np.random.default_rng([game, k, 1]), STEPS_PER_SECOND)
            for k in range(KARTS)
        ]  # fmt: skip
        self.renderer.reset()

    def state(self):
        """The current race state, as the renderer takes it (numpy)."""
        if self.host is None:
            now = dict(
                kart=self.now["kart"][0, -1], items=self.now["items"][0, -1], item_boxes=self.now["boxes"][0, -1]
            )
            self.host = {k: v.double().cpu().numpy() for k, v in (now | dict(race=self.now["race"][0])).items()}
        return {k: v.copy() for k, v in self.host.items()}

    def draw(self, kart, still=False):
        """Kart `kart`'s view of the current state; still: the race stands on the grid (its countdown)."""
        state = self.state()
        if still:
            state["race"][:] = GRID_RACE
        return self.renderer.render(state, {f"view_{kart}"})[f"view_{kart}"]

    def _bot_keys(self, kart):
        from recorder.bot.driver import ACTION_KEYS

        bits = np.array([self.key_bits[BOT_KEYS[a]] for a in ACTION_KEYS], np.int64)
        c, out = self.col, np.zeros(KARTS, np.int64)
        th = 2 * np.arctan2(kart[:, c["qy"]], kart[:, c["qw"]])
        for k in range(KARTS):
            facts = dict(
                location=kart[k, [c["x"], c["y"], c["z"]]],
                forward=np.array([np.sin(th[k]), 0.0, np.cos(th[k])]),
                speed=float(kart[k, c["speed"]]),
            )
            if "up_x" in c:
                facts.update(heading=th[k], up=kart[k, [c[n] for n in ("up_x", "up_y", "up_z")]])
            out[k] = int((self.drivers[k].act(facts, self.steps) * bits).sum())
        return out

    @torch.no_grad()
    def step(self, held):
        """One step of the race. held: {kart: the names of the keys its player holds (PLAYER_KEYS)}; the bot drives
        the other karts. It drives every kart, so it picks up a kart a player leaves where it is."""
        keys = self._bot_keys(self.state()["kart"])
        for k, names in held.items():
            keys[k] = sum(self.key_bits[n] for n in names if n in PLAYER_KEYS)
        races, now = self.races, self.now
        keys_t = torch.from_numpy(keys).to(self.device)[None]
        keys_hist = torch.cat([now["keys"], keys_t[:, None]], 1)
        inp = races.encode_history(
            now["kart"], now["items"], now["boxes"], now["race"], keys_hist, self.chars, self.models
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            p = self.player(inp) if self.player is not None else self.model.play(inp, self.cache, self.flow_steps)
        nk, ni, nb, now["race"] = races.next_state(
            now["kart"][:, -1], now["items"][:, -1], now["boxes"][:, -1], now["race"], p
        )
        for name, x in (("kart", nk), ("items", ni), ("boxes", nb)):
            now[name] = torch.cat([now[name][:, 1:], x[:, None]], 1)
        now["keys"] = keys_hist[:, 1:]
        self.steps += 1
        self.host = None

    def standings(self):
        """Every kart's place, lap, time, held item and whether it finished, kart 0 first."""
        kart, c = self.state()["kart"], self.col
        out = []
        for k in range(KARTS):
            item = int(kart[k, c["item"]])
            out.append(
                dict(
                    place=int(kart[k, c["place"]]),
                    lap=int(kart[k, c["lap"]]),
                    finished=bool(kart[k, c["finished"]] > 0),
                    time=round(float(kart[k, c["time_ms"]]) / 1000, 2),
                    item="" if item == NO_ITEM else ITEMS.get(item, "item"),
                    roulette=bool(kart[k, c["roulette"]] != 0),
                    x=float(kart[k, c["x"]]),
                    z=float(kart[k, c["z"]]),
                )
            )
        return out

    def route(self):
        """The course for a map: the route the bot drives around a lap, (x, z) points, and the road's half width
        along it, in game units."""
        return dict(
            points=self.track.main.pts[:, [0, 2]].round(1).tolist(), half_width=float(np.median(self.track.half_width))
        )
