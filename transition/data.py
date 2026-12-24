"""Race files to a training cache, the cache to batches, and predictions back to race states.

    python -m transition.data build --out CACHE RACES_FOLDER [...] [--meta META] [--rom roms/mkds.nds]

`build` writes flat arrays (.npy) with every step of every race, each race's offset, seed, characters and karts, the
course's state spec found from its races (transition.state.course) in meta.json, the item boxes without their
one-frame glitches (boxes_clean.npy), and the course's route from the ROM for the bot (track.npz). With --meta (the
meta.json a model was trained with) the races are laid out as that model reads them instead. Races whose seed is a
multiple of 20 are held out for validation.

Training keeps the arrays memory-mapped and gathers each batch's sequences there; encoding runs on the GPU (Races).
"""

import argparse
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transition.state.fields import (
    BOX_POSITION,
    CHARACTERS,
    ITEM_TYPES,
    KARTS,
    KEY_BITS,
    LAP_STEP,
    POSITION,
    TAKE_RADIUS,
    TIMERS,
)
from transition.state.spec import Spec

VALIDATION_EVERY = 20  # races with seed % 20 == 0 are held out
ARRAYS = dict(kart=np.float32, items=np.float32, race=np.float32, keys=np.uint16, boxes=np.float32)
# A floating item box moving more than this in one step (game units) has jumped (back to the top of its lane after a
# waterfall, say): its next position is then predicted outright. Drifting and falling, a box moves less in all but
# 0.03% of the steps recorded on Yoshi Falls.
BOX_JUMP = 40.0
# A one-step box glitch: this far off the midpoint of its neighbours, which are this close (game units).
GLITCH_OFF, GLITCH_SPAN = 20.0, 80.0
# A box or course object whose place spreads less than this (game units) stays in place: most never move, and
# Delfino Square has four that bob (spread up to 5). What travels spreads over hundreds.
STAYS = 20.0
# The fields Diffusion Forcing noises: motion only. Timers, counters and discrete fields are never noised (history
# noise on the star timer blurs "off" against its start value).
FORCED_KART = ("x", "y", "z", "vx", "vy", "vz", "qy", "qw", "speed")
# The continuous fields self-resampled history regenerates: position to race progress, not the timers.
MOTION = 14
RACING = 1  # race phase once the countdown is over
LAYOUT = ("spec", "kart_fields", "item_box_fields", "item_boxes", "objects")  # what of meta.json a model reads


# ---------- building a cache ----------


def _length(f):
    import h5py

    with h5py.File(f, "r") as h:
        return len(h["kart"])


def _fill(job):
    import h5py

    from transition.state.course import box_rows, kart_columns

    f, start, out, objects = job
    with h5py.File(f, "r") as h:
        a = h.attrs
        data = dict(
            kart=h["kart"][:], items=h["items"][:], race=h["race"][:], keys=h["keys"][:], boxes=h["item_boxes"][:]
        )
        if objects is not None:  # the course's own columns (transition.state.course)
            data["kart"] = kart_columns(h, objects["bits"])
            data["boxes"] = box_rows(h, objects["words"], objects["width"])
        info = dict(
            seed=int(a["seed"]),
            characters=[CHARACTERS.index(c) for c in json.loads(a["characters"])],
            kart_models=json.loads(a["kart_models"]),
            clean=json.loads(a.get("clean_drivers", "[]")),
        )
    for name, x in data.items():
        m = np.load(Path(out) / f"{name}.npy", mmap_mode="r+")
        m[start : start + len(x)] = x
        m.flush()
    return info


def build(out, folders, rom="roms/mkds.nds", layout=None, workers=16):
    """The cache of the race files in `folders`; layout: the meta.json of a model whose layout to use."""
    import h5py

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for folder in folders for f in Path(folder).glob("race_*.h5"))
    if not files:
        raise SystemExit(f"no race files in {folders}")
    with mp.get_context("spawn").Pool(workers) as pool:
        lengths = pool.map(_length, files, chunksize=64)
    tracks = set()
    for f in files:
        with h5py.File(f, "r") as h:
            tracks.add(str(h.attrs["track"]))
    if len(tracks) > 1:
        raise SystemExit(f"one course per cache; these races are on {sorted(tracks)}")
    with h5py.File(files[0], "r") as h:
        a = h.attrs
        meta = dict(
            kart_fields=json.loads(a["kart_fields"]),
            item_types=json.loads(a["item_types"]),
            key_bits=json.loads(a["key_bits"]),
            track=str(a["track"]),
            laps=int(a["laps"]),
            item_box_fields=json.loads(a["item_box_fields"]),
            item_boxes=h["item_boxes"].shape[1],
        )
        shapes = {n: h[n].shape[1:] for n in ("kart", "items", "race", "keys")} | dict(boxes=h["item_boxes"].shape[1:])
    if layout is not None:
        if str(layout["track"]) != meta["track"]:
            raise SystemExit(f"the model reads {layout['track']}, these races are on {meta['track']}")
        meta.update({k: layout[k] for k in LAYOUT if k in layout})
    else:
        from transition.state.course import find

        meta.update(find(files))
    objects = meta.get("objects")
    if objects is not None:
        shapes["kart"] = (KARTS, len(meta["kart_fields"]))
        shapes["boxes"] = (meta["item_boxes"], len(meta["item_box_fields"]))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    for name, dtype in ARRAYS.items():
        np.lib.format.open_memmap(out / f"{name}.npy", "w+", dtype, (int(offsets[-1]), *shapes[name])).flush()
    with mp.get_context("spawn").Pool(workers) as pool:
        jobs = [(str(f), int(s), str(out), objects) for f, s in zip(files, offsets[:-1], strict=True)]
        infos = pool.map(_fill, jobs, chunksize=16)
    np.save(out / "characters.npy", np.array([i["characters"] for i in infos], np.int64))
    np.save(out / "kart_models.npy", np.array([i["kart_models"] for i in infos], np.int64))
    np.save(out / "offsets.npy", offsets)
    seeds = np.array([i["seed"] for i in infos], np.int64)
    np.save(out / "seeds.npy", seeds)
    clean = np.zeros((len(infos), KARTS), bool)  # the karts the bot drove well (Style.clean)
    for r, info in enumerate(infos):
        clean[r, info["clean"]] = True
    np.save(out / "clean_drivers.npy", clean)
    meta.update(races=len(files), steps=int(offsets[-1]))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    glitches = clean_boxes(out)
    from recorder.bot.track import Track

    Track.from_rom(rom, meta["track"]).save(out / "track.npz")
    validation = int((seeds % VALIDATION_EVERY == 0).sum())
    return dict(races=len(files), steps=int(offsets[-1]), validation=validation, box_glitches_removed=glitches)


def clean_boxes(cache, chunk=1_000_000):
    """Write boxes_clean.npy next to boxes.npy: the item boxes with their one-frame glitches taken out, or a link to
    boxes.npy when there are none. Returns the number of steps changed.

    The game can start its next update before an emulated frame ends, and a state read at that end then catches a
    floating box halfway through its path evaluation (four weighted points summed into its position), anywhere from a
    few units to most of its distance from the origin off its path. To a model that is noise it cannot predict. A
    step whose position is more than GLITCH_OFF from the midpoint of the steps before and after, while those two are
    within GLITCH_SPAN of each other (within the same race), gets that midpoint: drifting and falling stay close to
    it, and a restart does not come back. Course objects are left as recorded."""
    cache = Path(cache)
    spec = Spec.from_meta(json.loads((cache / "meta.json").read_text()))
    src = np.load(cache / "boxes.npy", mmap_mode="r")
    items = src.shape[1] - spec.object_rows
    offsets = np.load(cache / "offsets.npy")
    race_of = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    xyz = slice(1 + BOX_POSITION[0], 2 + BOX_POSITION[-1])
    steps, rows, places = [], [], []
    for a in range(0, len(src), chunk):
        lo, hi = max(a - 1, 0), min(a + chunk + 1, len(src))
        p = np.array(src[lo:hi, :items, xyz])
        mid = (p[:-2] + p[2:]) / 2
        off = np.linalg.norm(p[1:-1] - mid, axis=-1)
        close = np.linalg.norm(p[2:] - p[:-2], axis=-1) < GLITCH_SPAN
        r = race_of[lo:hi]
        same = (r[:-2] == r[1:-1]) & (r[2:] == r[1:-1])
        t, k = np.nonzero((off > GLITCH_OFF) & close & same[:, None])
        steps.append(t + lo + 1), rows.append(k), places.append(mid[t, k])
    steps, rows, places = np.concatenate(steps), np.concatenate(rows), np.concatenate(places)
    out = cache / "boxes_clean.npy"
    out.unlink(missing_ok=True)
    if not len(steps):
        out.symlink_to("boxes.npy")
        return 0
    shutil.copyfile(cache / "boxes.npy", out)
    clean = np.load(out, mmap_mode="r+")
    clean[steps, rows, xyz] = places
    clean.flush()
    return len(steps)


# ---------- the cache in training and play ----------


class Races:
    """A cache cut into sequences of `window` steps, the steps the model sees, each its own tokens. Arrays stay in RAM
    (memory-mapped); a batch is gathered there and moved to `device`.

    forcing: Diffusion Forcing (Chen et al. 2024). Each step of a training sequence gets its own noise level, up to
    `forcing` (in units of one step's change of each field), on motion only (FORCED_KART, live items' positions and
    motion, boxes' positions); the model is told the levels (inputs["history_level"]) and the target is the true next
    step from the noised state, so it learns to land back on the truth from a slightly wrong past.
    height_drift: karts lifted off the road, or sunk in it, for a stretch of their history (up to about this many game
    units), the target still the true next state: a height is built from its small changes only, and nothing else
    teaches a model to come back to the road when they add up wrong.
    object_drift: the same for item boxes and course objects: this share of them is out of place for a stretch of
    their history (_object_drift).
    """

    def __init__(self, cache, device, window=96, forcing=0.0, height_drift=0.0, object_drift=0.0):
        cache = Path(cache)
        self.device, self.window = device, int(window)
        self.forcing, self.height_drift, self.object_drift = forcing, height_drift, object_drift
        self.meta = json.loads((cache / "meta.json").read_text())
        self.spec = Spec.from_meta(self.meta)
        self.box_cols = self.spec.box_columns
        self.laps = int(self.meta.get("laps", 3))
        boxes = "boxes_clean" if (cache / "boxes_clean.npy").exists() else "boxes"
        self.arr = {n: np.load(cache / f"{boxes if n == 'boxes' else n}.npy", mmap_mode="r") for n in ARRAYS}
        offsets, seeds = np.load(cache / "offsets.npy"), np.load(cache / "seeds.npy")
        self.characters = torch.from_numpy(np.load(cache / "characters.npy")).to(device)
        self.kart_models = torch.from_numpy(np.load(cache / "kart_models.npy")).to(device)
        self.track_file = cache / "track.npz"
        self.clean = np.load(cache / "clean_drivers.npy") if (cache / "clean_drivers.npy").exists() else None
        self.col = {n: i for i, n in enumerate(self.meta["kart_fields"])}
        self.cont_cols = torch.tensor([self.col[n] for n in self.spec.continuous], device=device)
        self.timer_cols = torch.tensor([self.col[n] for n in TIMERS], device=device)
        up = [self.col[n] for n in ("up_x", "up_y", "up_z") if n in self.col]
        self.up_cols = up if len(up) == 3 else None
        self.key_masks = torch.tensor([self.meta["key_bits"][b] for b in KEY_BITS], device=device)
        self.item_type = torch.tensor([ITEM_TYPES.index(t) for t in self.meta["item_types"]], device=device)
        self.boxes = self.meta["item_boxes"]
        race_of = np.repeat(np.arange(len(seeds)), np.diff(offsets))
        t_in_race = np.arange(offsets[-1]) - offsets[race_of]
        T = np.diff(offsets)[race_of]
        self.reach = self.window - 1  # steps back the oldest step seen is
        val_race = seeds % VALIDATION_EVERY == 0
        self.race_of_np, self.offsets, self.seeds = race_of, offsets, seeds
        self.val_races = np.flatnonzero(val_race)
        # windows: the steps whose next step a model can be asked for, with a whole window of history before them;
        # starts: the first steps of whole training sequences (W generated steps need states s..s+W)
        ok = (t_in_race >= self.reach) & (t_in_race + 1 < T)
        self.windows = {"train": np.flatnonzero(ok & ~val_race[race_of]), "val": np.flatnonzero(ok & val_race[race_of])}
        fits = t_in_race + self.window < T
        self.starts = {
            "train": np.flatnonzero(fits & ~val_race[race_of]),
            "val": np.flatnonzero(fits & val_race[race_of]),
        }
        self.stats = None

    def take(self, name, idx):
        """Rows `idx` (a numpy integer array of any shape) of an array, on the device."""
        x = self.arr[name][np.asarray(idx).ravel()]
        x = torch.from_numpy(np.ascontiguousarray(x)).reshape(*np.shape(idx), *x.shape[1:])
        return x.to(self.device, non_blocking=True)

    def race_of(self, idx):
        return torch.from_numpy(self.race_of_np[np.asarray(idx)]).to(self.device)

    def jumped(self, change):
        """Whether each box row's change (..., rows, box_continuous) is a jump: an item box's position moving over
        BOX_JUMP, or with the spec's box_jump, any column of any row changing by more than its threshold. BOX_JUMP is
        measured on floating item boxes: a course object can move faster."""
        out = change[..., list(BOX_POSITION)].norm(dim=-1) > BOX_JUMP
        if self.spec.object_rows:
            out[..., -self.spec.object_rows :] = False
        if self.spec.box_jump is not None:
            thr = torch.tensor(self.spec.box_jump, device=change.device, dtype=change.dtype)
            out = out | (change.abs() > thr).any(-1)
        return out

    # ---------- statistics ----------

    def sample_steps(self, samples, seed=0, run=64):
        """About `samples` training steps, sorted: stretches of `run` steps at random places, which a disk or a
        network reads far faster than scattered steps."""
        w = self.windows["train"]
        at = np.random.default_rng(seed).choice(len(w), min(max(samples // run, 1), len(w)), replace=False)
        return np.unique(w[np.minimum(at[:, None] + np.arange(run), len(w) - 1)])

    def fit_stats(self, samples=200_000, seed=0):
        """Mean and spread of every continuous input and target, from training steps."""
        idx = self.sample_steps(samples, seed)
        cur, nxt = self.take("kart", idx), self.take("kart", idx + 1)
        it, it1 = self.take("items", idx), self.take("items", idx + 1)
        both = (it[..., 0] > 0) & (it1[..., 0] > 0)
        spawn = (it[..., 0] <= 0) & (it1[..., 0] > 0)
        bx, bx1 = self.take("boxes", idx), self.take("boxes", idx + 1)
        move = bx1[..., self.box_cols] - bx[..., self.box_cols]
        jumped = self.jumped(move)

        def ms(x):
            x = x.reshape(-1, x.shape[-1]).float()
            return torch.stack([x.mean(0), x.std(0).clamp_min(1e-3)])

        self.stats = dict(
            cont=ms(cur[..., self.cont_cols]),
            delta=ms(self.delta(cur, nxt)),
            item_abs=ms(it1[..., 1:][spawn | both]),
            item_delta=ms((it1[..., 1:] - it[..., 1:])[both]),
            box_abs=ms(bx[..., self.box_cols]),
            box_delta=ms(move),
            box_move=ms(move[~jumped]),
            box_restart=ms(bx1[..., self.box_cols][jumped]),
        )
        return self.stats

    def fit_roads(self, samples=2_000_000, seed=0, cell=8.0, levels=8):
        """The heights karts are recorded at in each cell of the course (stats["roads"], (levels, Z, X), nan where
        there is none; roads that cross are levels of their own), from training steps. An input then says how far a
        kart is from the nearest (roads_height): on a course that climbs, a height is too coarse in the spread of all
        heights to tell a kart on its road from one floating over it."""
        idx = self.sample_steps(samples, seed)
        cols = [self.col[n] for n in ("x", "y", "z", "falling")]
        k = np.concatenate([self.arr["kart"][i][..., cols].reshape(-1, 4) for i in np.array_split(idx, 64)])
        x, y, z = k[k[:, 3] == 0, :3].astype(np.float64).T
        x0, z0 = x.min(), z.min()
        X, Z = int((x.max() - x0) / cell) + 1, int((z.max() - z0) / cell) + 1
        place = ((z - z0) / cell).astype(np.int64) * X + ((x - x0) / cell).astype(np.int64)
        part = np.floor(y / 64).astype(np.int64)
        part -= part.min()
        key, of, n = np.unique(place * (part.max() + 1) + part, return_inverse=True, return_counts=True)
        total = np.bincount(of, y)
        there = n >= 3
        place, total, n = key[there] // (part.max() + 1), total[there], n[there]
        mean = total / n
        new = np.r_[True, (place[1:] != place[:-1]) | (np.diff(mean) > 48)]  # a road cut in two by the parts is one
        level = np.cumsum(new) - 1
        mean, place = np.bincount(level, total) / np.bincount(level, n), place[new]
        first = np.r_[True, place[1:] != place[:-1]]
        rank = np.arange(len(place)) - np.flatnonzero(first)[np.cumsum(first) - 1]
        roads = np.full((levels, Z * X), np.nan, np.float32)
        keep = rank < levels
        roads[rank[keep], place[keep]] = mean[keep]
        self.stats["roads"] = torch.from_numpy(roads.reshape(levels, Z, X)).to(self.device)
        self.stats["roads_at"] = torch.tensor([x0, z0, cell], dtype=torch.float32, device=self.device)

    def fit_box_own(self, samples=500_000, seed=0):
        """What is usual for each value of each box and course object row, from training steps: box_own (2, rows,
        columns), its mean, and its spread or what such a value changes in a step if that is more; box_spread, the
        spread alone, 0 for what never changes. An input then says how far from usual each value is: in the spread
        over all rows, a bumper out of its place cannot be told from one in it."""
        idx = self.sample_steps(samples, seed)
        n, total, square, zero = 0, 0.0, 0.0, None
        for steps in np.array_split(idx, max(len(idx) // 12_800, 1)):
            x = np.asarray(self.arr["boxes"][steps])[..., self.box_cols].astype(np.float64)
            zero = x[0] if zero is None else zero  # counted from a first value, so what never changes gives 0 exactly
            n, total, square = n + len(x), total + (x - zero).sum(0), square + ((x - zero) ** 2).sum(0)
        spread = np.sqrt(np.maximum(square / n - (total / n) ** 2, 0))
        spread[square == 0] = 0
        put = lambda a: torch.from_numpy(a.astype(np.float32)).to(self.device)
        scale = torch.maximum(put(spread), self.stats["box_move"][1])
        self.stats |= dict(box_own=torch.stack([put(zero + total / n), scale]), box_spread=put(spread))

    def stays(self):
        """(rows, columns): the values of the box and object rows that keep to one: what never changes, and the place
        of a row that stays in place (STAYS)."""
        spread = self.stats["box_spread"]
        stays = spread == 0
        stays[:, list(BOX_POSITION)] = (spread[:, list(BOX_POSITION)] < STAYS).all(-1, keepdim=True)
        return stays

    def own_restarts(self):
        """Give what a row keeps to (stays) a restart of its own: at the scale of what is usual for it (box_own;
        box_restart by row). A row restarts whole, and at the scale of all rows' restarts, the course's, a taken box
        would come back beside its place."""
        st = self.stats
        if st["box_restart"].dim() == 2:
            st["box_restart"] = torch.where(self.stays(), st["box_own"], st["box_restart"][:, None])

    def roads_height(self, xyz):
        """Each kart's height over the nearest road of its cell (stats["roads"]), at three scales, and whether there is
        one: xyz (..., 3) -> (..., 4)."""
        roads = self.stats["roads"]
        x0, z0, cell = self.stats["roads_at"]
        ix = ((xyz[..., 0] - x0) / cell).long().clamp(0, roads.shape[2] - 1)
        iz = ((xyz[..., 2] - z0) / cell).long().clamp(0, roads.shape[1] - 1)
        over = xyz[..., 1] - roads[:, iz, ix]  # (levels, ...)
        far = torch.where(over.isnan(), torch.full_like(over, 1e6), over.abs())
        over = over.nan_to_num(0.0).gather(0, far.argmin(0, keepdim=True))[0]
        known = (far.amin(0) < 1e6).to(over.dtype)
        return torch.stack([known] + [known * torch.tanh(over / s) for s in (4.0, 16.0, 64.0)], -1)

    def load_stats(self, stats):
        self.stats = {k: v.to(self.device) for k, v in stats.items()}

    def delta(self, cur, nxt):
        """The change of the continuous fields from cur to nxt."""
        return nxt[..., self.cont_cols] - cur[..., self.cont_cols]

    # ---------- encoding ----------

    def _kart_features(self, kart, noise=0.0):
        """A kart's features in each step (B, T, 8, F) and its normalized continuous values. History noise on
        positions is a share of their change in one step (about 1 unit at 0.03)."""
        st = self.stats
        cont = (kart[..., self.cont_cols] - st["cont"][0]) / st["cont"][1]
        if noise:
            n = noise * torch.randn_like(cont)
            n[..., list(POSITION)] *= st["delta"][1][:3] / st["cont"][1][:3]
            cont = cont + n
        parts = [cont, (kart[..., self.col["lap"]] / 5.0)[..., None]]
        for name, classes in self.spec.categorical:
            idx = self.classes(kart[..., self.col[name]], classes)
            parts.append(F.one_hot(idx, len(classes)).float())
        bumped = kart[..., self.col["bumped"]].to(torch.int64)
        bump_bits = ((bumped[..., None] >> torch.arange(KARTS, device=self.device)) & 1).float()
        parts.append(torch.zeros_like(bump_bits))  # bumps enter as pairs of karts (bumped_prev)
        parts.append((kart[..., self.timer_cols] > 0.5).float())
        return torch.cat(parts, -1), bump_bits, cont

    def _item_box_features(self, items, boxes, noise=0.0):
        """Item and box features in each step; history noise as a share of one step's change, so the model learns to
        bring an item or a box that is a little off its path back onto it."""
        st = self.stats
        active = items[..., :1]
        pos = (items[..., 1:4] - st["item_abs"][0][:3]) / st["item_abs"][1][:3]
        vel = (items[..., 4:7] - st["item_abs"][0][3:]) / st["item_abs"][1][3:]
        if noise:
            pos = pos + noise * (st["item_delta"][1][:3] / st["item_abs"][1][:3]) * torch.randn_like(pos)
            vel = vel + noise * torch.randn_like(vel)
        item = torch.cat([active, pos * active, vel * active], -1)
        bcont = (boxes[..., self.box_cols] - st["box_abs"][0]) / st["box_abs"][1]
        if noise:
            bcont = bcont + noise * (st["box_move"][1] / st["box_abs"][1]) * torch.randn_like(bcont)
        return item, torch.cat([boxes[..., :1], bcont], -1)

    def encode_steps(self, kart, items, boxes, race, keys, chars, models, noise=0.0, levels=None, flat=False):
        """The model's inputs: every step its own tokens. kart (B, T, 8, F), items (B, T, 75, 7), boxes (B, T, nb, F),
        race (B, T, 3), keys (B, T, 8) raw bits (the keys held after each step), chars and models (B, 8); levels
        (B, T): each step's Diffusion Forcing noise level. The "seq_" entries hold every step; the plain entries are
        the steps the model generates the next step of: every step, flattened to B * T (flat=True, training), or the
        last one (play)."""
        st = self.stats
        B, T = kart.shape[:2]
        kart_feat, bump_bits, cont = self._kart_features(kart, noise)
        item_feat, box_feat = self._item_box_features(items, boxes, noise)
        norm = lambda p: (p - st["cont"][0][:3]) / st["cont"][1][:3]
        xyz = [self.col["x"], self.col["y"], self.col["z"]]
        seq = dict(
            seq_kart=kart_feat,
            seq_keys=((keys[..., None].to(torch.int64) & self.key_masks) > 0).float(),
            seq_item=item_feat,
            seq_box=box_feat,
            seq_race=torch.stack([race[..., 0] / 6000.0, race[..., 1], race[..., 2] / KARTS], -1),
            seq_kart_world=cont[..., list(POSITION)] * st["cont"][1][:3] + st["cont"][0][:3],
            seq_kart_pos=norm(kart[..., xyz]),
            seq_item_pos=norm(items[..., 1:4]),
            seq_item_active=items[..., 0] > 0,
            seq_box_pos=norm(boxes[..., 2:5]),
            seq_box_now_present=boxes[..., 0] > 0,
            seq_bumped_prev=bump_bits > 0,
            history_level=torch.zeros(B, T, device=self.device) if levels is None else levels,
        )
        if "roads" in st:
            seq["seq_height"] = self.roads_height(kart[..., xyz])
        if "box_own" in st:
            far = (boxes[..., self.box_cols] - st["box_own"][0]) / st["box_own"][1]
            seq["seq_box_own"] = torch.cat([torch.tanh(far), torch.tanh(far / 8)], -1)
        step = {}
        for name in ("kart_pos", "item_pos", "item_active", "box_pos", "box_now_present", "bumped_prev"):
            x = seq["seq_" + name]
            step[name] = x.reshape(B * T, *x.shape[2:]) if flat else x[:, -1]
        return dict(seq, **step, chars=chars, models=models, item_type=self.item_type.expand(B, -1))

    def encode_history(self, kart, items, boxes, race_now, keys, chars, models):
        """The model's inputs in play, from the last W raw states (kart (B, W, 8, F), items, boxes), the race row of
        the last one (B, 3) and the keys held after each of them (B, W, 8), the last the keys of the step to
        generate. The clock runs 4 frames a step back from the last one, the phase is the last one's, and the
        finished count the karts finished then."""
        H = kart.shape[1]
        back = torch.arange(H - 1, -1, -1, device=self.device, dtype=race_now.dtype) * 4
        frame = (race_now[:, None, 0] - back).clamp_min(0)
        phase = race_now[:, None, 1].expand(-1, H)
        finished = (kart[..., self.col["finished"]] > 0).sum(-1).to(race_now.dtype)
        race = torch.stack([frame, phase, finished], -1)
        return self.encode_steps(kart, items, boxes, race, keys, chars, models)

    def classes(self, values, classes):
        c = torch.tensor(classes, dtype=values.dtype, device=self.device)
        return (values[..., None] - c).abs().argmin(-1)

    def targets(self, cur, nxt, it, it1, bx, bx1):
        """Training targets for the step from cur to nxt (karts), it to it1 (items), bx to bx1 (boxes)."""
        st = self.stats
        out = dict(cont=(self.delta(cur, nxt) - st["delta"][0]) / st["delta"][1])
        # race progress is computed from lap and lap progress in next_state, not learned
        out["cont"][..., list(self.spec.continuous).index("race_progress")] = 0
        out["cat"] = torch.stack([self.classes(nxt[..., self.col[n]], c) for n, c in self.spec.categorical], -1)
        lap_step = (nxt[..., self.col["lap"]] - cur[..., self.col["lap"]]).clamp(0, 1)
        out["lap"] = self.classes(lap_step, LAP_STEP)
        bumped = nxt[..., self.col["bumped"]].to(torch.int64)
        out["bumped"] = ((bumped[..., None] >> torch.arange(KARTS, device=self.device)) & 1).float()
        a0, a1 = it[..., 0] > 0, it1[..., 0] > 0
        out["item_active"] = a1.long()
        out["item_both"], out["item_spawn"] = a0 & a1, ~a0 & a1
        out["item_delta"] = ((it1[..., 1:] - it[..., 1:]) - st["item_delta"][0]) / st["item_delta"][1]
        out["item_abs"] = (it1[..., 1:] - st["item_abs"][0]) / st["item_abs"][1]
        out["box_present"] = (bx1[..., 0] > 0).long()
        out["timer_on"] = (nxt[..., self.timer_cols] > 0.5).float()
        was = bx[..., 0] > 0
        taken = was & (bx1[..., 0] <= 0)
        d = (cur[..., [self.col["x"], self.col["z"]]][:, :, None] - bx[..., [2, 4]][:, None]).norm(dim=-1)  # (B, 8, nb)
        taker = F.one_hot(d.argmin(1), KARTS).transpose(1, 2).float()  # the nearest kart to each box
        took = taken & (d.min(1).values < TAKE_RADIUS)
        out["box_take"] = taker * took[:, None].float()
        out["box_taker"] = torch.where(took, d.argmin(1), torch.full_like(d.argmin(1), KARTS))  # KARTS: nobody
        out["box_was_present"] = was
        change = bx1[..., self.box_cols] - bx[..., self.box_cols]
        out["box_restart"] = self.jumped(change).long()
        out["box_delta"] = (change - st["box_move"][0]) / st["box_move"][1]
        out["box_abs"] = (bx1[..., self.box_cols] - st["box_restart"][0]) / st["box_restart"][1]
        return out

    # ---------- batches ----------

    def sequences(self, split, size, rng):
        """Raw arrays of `size` random sequences: states and keys of W + 1 steps."""
        starts = self.starts[split][rng.integers(0, len(self.starts[split]), size)]
        steps = np.sort(starts)[:, None] + np.arange(self.window + 1)
        r = self.race_of(steps[:, 0])
        raw = {n: self.take(name, steps) for n, name in (("k", "kart"), ("it", "items"), ("bx", "boxes"))}
        raw.update(race=self.take("race", steps), keys=self.take("keys", steps))
        raw.update(chars=self.characters[r], models=self.kart_models[r])
        return raw

    def from_sequences(self, raw, noise=0.0, forced=False, true_next=None):
        """Inputs and targets of sequences from their raw arrays: every one of the W steps is a generated step, its
        target the step after it. forced: Diffusion Forcing noise on each step's motion (its own level), the target
        then the true next step from the noised state; otherwise `noise` on the history. true_next (B, W, 8, F): the
        kart states the targets go to, when raw["k"] holds regenerated ones."""
        k, it, bx = raw["k"], raw["it"], raw["bx"]
        hk, hi, hb, levels = k[:, :-1], it[:, :-1], bx[:, :-1], None
        if self.forcing and forced:
            hk, hi, hb, levels = self.forced(hk, hi, hb)
            noise = 0.0
        inputs = self.encode_steps(
            hk, hi, hb, raw["race"][:, :-1], raw["keys"][:, :-1], raw["chars"], raw["models"], noise, levels, flat=True
        )
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        nxt = k[:, 1:] if true_next is None else true_next
        targets = self.targets(flat(hk), flat(nxt), flat(hi), flat(it[:, 1:]), flat(hb), flat(bx[:, 1:]))
        return inputs, targets

    def batch(self, split, size, rng, noise=0.0):
        """A batch of random sequences: (inputs, targets); training ones with Diffusion Forcing."""
        return self.from_sequences(self.sequences(split, size, rng), noise, forced=split == "train")

    def window_of(self, idx):
        """Inputs and targets of the steps after idx, each seen with its whole window of history."""
        hist = idx[:, None] + np.arange(-self.reach, 1)
        r = self.race_of(idx)
        k, it, bx = (self.take(n, np.concatenate([hist, idx[:, None] + 1], 1)) for n in ("kart", "items", "boxes"))
        inputs = self.encode_steps(
            k[:, :-1],
            it[:, :-1],
            bx[:, :-1],
            self.take("race", hist),
            self.take("keys", hist),
            self.characters[r],
            self.kart_models[r],
        )
        return inputs, self.targets(k[:, -2], k[:, -1], it[:, -2], it[:, -1], bx[:, -2], bx[:, -1])

    def forced(self, k, it, bx):
        """Diffusion Forcing noise on the steps of k, it, bx (B, H, ...): the noised copies and the level of each step
        (B, H). See the class docstring."""
        st = self.stats
        B, H = k.shape[:2]
        level = torch.rand(B, H, device=self.device) * self.forcing
        if self.object_drift:  # half the sequences have only the drifts, at the level play tells: a history taken as
            level = level * (torch.rand(B, 1, device=self.device) < 0.5)  # exact has to be put right too
        lv = level[..., None, None]
        k, it, bx = k.clone(), it.clone(), bx.clone()
        if self.height_drift:
            k[..., self.col["y"]] = k[..., self.col["y"]] + self._height_drift(B, H)
        cont = list(self.spec.continuous)
        cols = [self.col[n] for n in FORCED_KART]
        step = torch.stack([st["delta"][1][cont.index(n)] for n in FORCED_KART])
        k[..., cols] = k[..., cols] + lv * step * torch.randn_like(k[..., cols])
        k = self._unit_heading(k)
        if self.object_drift:
            bx[..., self.box_cols] = bx[..., self.box_cols] + self._object_drift(B, H)
        live = (it[..., :1] > 0).to(it.dtype)
        it[..., 1:] = it[..., 1:] + live * lv * st["item_delta"][1] * torch.randn_like(it[..., 1:])
        box_step = st["box_move"][1][list(BOX_POSITION)]
        pos = [self.box_cols[i] for i in BOX_POSITION]
        bx[..., pos] = bx[..., pos] + lv * box_step * torch.randn_like(bx[..., pos])
        return k, it, bx, level

    def _object_drift(self, B, H):
        """(B, H, rows, columns): how far each value of the item boxes and course objects is off at each step, as
        _height_drift for karts. The place of a row that stays in place can be off by any distance, as after a bad
        restart; where a row is on its way, and a box's timer, only it can say."""
        st = self.stats
        rows, cols = st["box_own"].shape[1:]
        first, step = rows - self.spec.object_rows, st["box_move"][1]
        pos = list(BOX_POSITION)
        stays, size = self.stays(), torch.maximum(st["box_spread"], 16 * step)
        size[:, pos] = torch.where(stays[:, pos], size[:, pos], 0.0)
        size[:first] = torch.where(stays[:first], size[:first], 0.0)
        if self.spec.box_jump is not None:  # further, going back would be a jump (jumped), predicted another way
            size = torch.minimum(size, 0.9 * torch.tensor(self.spec.box_jump, device=self.device, dtype=size.dtype))
        rand = lambda *s: torch.rand(s, device=self.device)
        off = (rand(B, 1, rows, 1) < self.object_drift) & ((rand(B, 1, rows, cols) < 0.5) | (rand(B, 1, rows, 1) < 0.5))
        error = size * rand(B, 1, rows, cols) ** 2 * torch.where(rand(B, 1, rows, cols) < 0.5, 1.0, -1.0) * off
        lost = torch.where(rand(B, 1, rows, 1) < 0.25, 100 ** rand(B, 1, rows, 1), 1.0)
        error[..., pos] = error[..., pos] * lost
        start, length, growth = rand(B, 1, rows, 1) * H, 1 + rand(B, 1, rows, 1) * H, 1 + 31 * rand(B, 1, rows, 1)
        since = torch.arange(H, device=self.device)[None, :, None, None] - start
        return error * (since / growth).clamp(0, 1) * ((since >= 0) & (since < length))

    def _height_drift(self, B, H):
        """(B, H, 8): each kart's error in height at each step. Half the karts have one, over a random stretch of
        steps that it grows over; small ones are the most common."""
        shape = (B, 1, KARTS)
        rand = lambda: torch.rand(shape, device=self.device)
        size = self.height_drift * rand() ** 2 * torch.where(rand() < 0.75, 1.0, -1.0)  # above more than below
        start, length, growth = rand() * H, 1 + rand() * H, 1 + 31 * rand()
        since = torch.arange(H, device=self.device)[None, :, None] - start
        there = (since >= 0) & (since < length) & (rand() < 0.5)
        return size * (since / growth).clamp(0, 1) * there

    def _unit_heading(self, k):
        """k with each kart's heading (qy, qw) of unit length."""
        q = k[..., [self.col["qy"], self.col["qw"]]]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k[..., self.col["qy"]], k[..., self.col["qw"]] = q[..., 0], q[..., 1]
        return k

    # ---------- decoding ----------

    def next_state(self, cur, items, boxes, race, pred):
        """The next raw state from the current one and a sampled prediction (TransitionModel.sample): continuous
        changes (normalized), classes, lap step, bumps, timers, pickups, items and boxes."""
        st = self.stats
        nxt = cur.clone()
        nxt[..., self.cont_cols] = cur[..., self.cont_cols] + (pred["cont"] * st["delta"][1] + st["delta"][0])
        nxt = self._unit_heading(nxt)
        if self.up_cols is not None:
            up = nxt[..., self.up_cols]
            nxt[..., self.up_cols] = up / up.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        for j, (name, classes) in enumerate(self.spec.categorical):
            nxt[..., self.col[name]] = torch.tensor(classes, dtype=cur.dtype, device=self.device)[pred["cat"][..., j]]
        nxt[..., self.col["lap"]] = cur[..., self.col["lap"]] + pred["lap"].to(cur.dtype)
        # As the game computes it (to within its fixed-point rounding, in every recorded state).
        lap, progress = nxt[..., self.col["lap"]], nxt[..., self.col["lap_progress"]]
        nxt[..., self.col["race_progress"]] = (lap - 1 + progress) / self.laps
        weights = 2 ** torch.arange(KARTS, device=self.device)
        nxt[..., self.col["bumped"]] = (pred["bumped"].long() * weights).sum(-1).to(cur.dtype)
        race_next = race.clone()
        race_next[:, 0] = race[:, 0] + 4
        crossed = pred["lap"] > 0
        nxt[..., self.col["time_ms"]] = torch.where(
            crossed, (race_next[:, :1] * 1000 / 60).expand_as(crossed), cur[..., self.col["time_ms"]]
        )
        fin = nxt[..., self.col["finished"]] > 0
        race_next[:, 2] = fin.sum(-1).to(race.dtype)
        key = torch.where(fin, nxt[..., self.col["time_ms"]], 1e9 - nxt[..., self.col["race_progress"]] * 1e6)
        nxt[..., self.col["place"]] = key.argsort(-1).argsort(-1).to(cur.dtype) + 1
        on = pred["timer_on"] > 0
        t = nxt[..., self.timer_cols]
        nxt[..., self.timer_cols] = torch.where(on, t.clamp_min(1.0), torch.zeros_like(t))
        it = items.clone()
        a1 = pred["item_active"] > 0
        both = (items[..., 0] > 0) & a1
        spawn = (items[..., 0] <= 0) & a1
        moved = items[..., 1:] + pred["item_delta"] * st["item_delta"][1] + st["item_delta"][0]
        placed = pred["item_abs"] * st["item_abs"][1] + st["item_abs"][0]
        it[..., 1:] = torch.where(
            both[..., None], moved, torch.where(spawn[..., None], placed, torch.zeros_like(moved))
        )
        it[..., 0] = a1.to(items.dtype)
        bx = boxes.clone()
        moved = boxes[..., self.box_cols] + pred["box_delta"] * st["box_move"][1] + st["box_move"][0]
        placed = pred["box_abs"] * st["box_restart"][1] + st["box_restart"][0]
        bx[..., self.box_cols] = torch.where(pred["box_restart"].bool()[..., None], placed, moved)
        bx[..., 0] = pred["box_present"].to(boxes.dtype)
        return nxt, it, bx, race_next


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="a cache from folders of race files")
    b.add_argument("--out", required=True)
    b.add_argument("--rom", default="roms/mkds.nds", help="the course's route for the bot is read from it")
    b.add_argument("--meta", help="lay the races out as the model trained with this meta.json reads them")
    b.add_argument("--workers", type=int, default=16)
    b.add_argument("folders", nargs="+")
    args = p.parse_args()
    layout = json.loads(Path(args.meta).read_text()) if args.meta else None
    print(json.dumps(build(args.out, args.folders, args.rom, layout, args.workers)))


if __name__ == "__main__":
    main()
