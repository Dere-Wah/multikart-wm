"""A course's state spec, found from its recordings, and the cache columns it adds (transition.state.spec).

Race files (recorder.record) hold, besides the karts, items and item boxes: each kart's up direction and its game
state words (kart_extra, kart_flags), and every course map object's record (objects). `find` picks from a sample of
races what of these changes on this course; `kart_columns` and `box_rows` turn one race into the cache's kart and box
arrays with those columns added.
"""

import json

import numpy as np

from recorder.fields import (
    ITEM_BOX_FIELDS,
    KART_FIELDS,
    KART_FLAG_FIELDS,
    OBJECT_BASE,
    OBJECT_COUNTER,
    OBJECT_ROT_Y,
    OBJECT_STATE,
)
from transition.state.fields import CATEGORICAL, CONTINUOUS
from transition.state.spec import Spec

UP = ("up_x", "up_y", "up_z")
# A state bit is learned when it is set in at least this share of kart-steps and clear in as many;
# at most MAX_BITS of them, the least lopsided first.
BIT_SHARE, MAX_BITS = 1e-3, 24
FLOOR_SHARE = 1e-5  # a floor type is a class when this share of kart-steps is on it
# Object columns after the box ones (present, respawn, x, y, z), then up to MAX_WORDS columns of
# record words per object. A word is learned as what it holds, scaled per object, so it goes back into
# the record exactly (see _word_columns):
#   "fx"    a number (fixed point, / 4096), when it always fits 24 bits (exact in float32)
#   "hi"    the high 16 bits (signed) of a word that does not: flags, two packed halves
#   "lo"    its low 16 bits; of a packed word only the halves that change are learned
#   "ptr"   a pointer that changes (the point of a path an object is at): its index among the values
#           the recordings show
OBJECT_COLUMNS = ("vx", "vy", "vz", "rot_sin", "rot_cos", "counter", "state")
MAX_WORDS = 32
# Game units a frame. An object that is hit holds an impulse of thousands for one frame, which would set the
# scale of its column; what moves on a course stays far below this.
MAX_SPEED = 64.0
FX_LIMIT = 1 << 24
MAX_POINTERS = 256  # a changing pointer with more values than this is not learned
COPY_ERROR = 2 / 4096  # a word this close to a multiple of another column is a copy of it
# Record words never learned: those read above as columns, the config and course entry pointers,
# and what depends on the camera (clip area, visibility, alpha with distance) rather than the race.
SKIP_WORDS = {0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x64, 0x74, 0x78, 0x7C, 0x80, 0x84, 0x88, 0x8C, 0x94, 0x98, 0x9C}
RAM = (0x01FF8000, 0x02400000)  # ITCM to the end of main RAM: a word always in here is a pointer
# A change beyond JUMP_SCALE times the 90th percentile of a column's nonzero changes is a jump.
JUMP_SCALE = 6.0
SAMPLE_RACES = 24


def _bits(flags):
    """(name, field index, bit) of the state bits that change, from (T, 8, 3) uint32 words."""
    found = []
    for j, field in enumerate(KART_FLAG_FIELDS):
        v = flags[..., j].astype(np.int64)
        for b in range(32):
            share = float(((v >> b) & 1).mean())
            if BIT_SHARE <= share <= 1 - BIT_SHARE:
                found.append((min(share, 1 - share), f"{field}:{b}", j, b))
    found.sort(reverse=True)
    return [(n, j, b) for _, n, j, b in found[:MAX_BITS]]


def _word_columns(objects, sizes, known):
    """Per object row, its learned columns and its copies, from (T, n, words) uint32 records and the
    columns every object has (known: (T, n, K), what object_features and the position give).

    A column is [offset, kind, mean, scale], or for a pointer [offset, "ptr", mean, scale, values] (see
    OBJECT_COLUMNS), for the words that change and are not skipped. A word that is always a multiple of a
    column already kept, plus a constant, is not learned but written back from it: a copy is
    [offset, kind, source, factor, constant], the source counted over the known columns, then this
    object's own. Low halves that change like random numbers are left out."""
    columns, copies = [], []
    rng = np.random.default_rng(0)
    for i, size in enumerate(sizes):
        w = objects[:, i, : size // 4]
        found = []  # (offset, kind, values of a pointer, what it holds)
        for x in range(w.shape[1]):
            off = 4 * x
            if off in SKIP_WORDS:
                continue
            v = w[:, x]
            values = np.unique(v)
            if len(values) < 2:
                continue
            if np.all((v >= RAM[0]) & (v < RAM[1]) | (v == 0)):
                if len(values) <= MAX_POINTERS:
                    found.append((off, "ptr", values.tolist()))
            elif np.all(np.abs(v.view(np.int32).astype(np.int64)) < FX_LIMIT):
                found.append((off, "fx", None))
            else:
                found += [(off, k, None) for k, half in (("hi", v >> 16), ("lo", v & 0xFFFF)) if np.ptp(half)]
        kept, own = [], []
        copied = []
        for off, kind, values in found:
            x = _raw(w[:, off // 4], kind, values)
            if kind == "lo" and _random(x, rng):
                continue
            source = _source(x, [*known[:, i].T, *own])
            if source is not None:
                copied.append((off, kind, *source))
                continue
            kept.append([off, kind, float(x.mean()), float(x.std()), *([values] if kind == "ptr" else [])])
            own.append(x)
        # over MAX_WORDS, the columns taking the most values stay; a copy goes with its source
        most = sorted(range(len(kept)), key=lambda k: -len(np.unique(own[k])))[:MAX_WORDS]
        place = {k: n for n, k in enumerate(sorted(most))}
        K = known.shape[-1]
        columns.append([kept[k] for k in place])
        copies.append(
            [[o, k, s if s < K else K + place[s - K], a, b] for o, k, s, a, b in copied if s < K or s - K in place]
        )
    return columns, copies


def _source(x, columns):
    """(index, factor, constant) of the first of `columns` that gives x exactly, or None."""
    for n, c in enumerate(columns):
        lo, hi = c.argmin(), c.argmax()
        if c[hi] == c[lo]:
            continue
        a = (x[hi] - x[lo]) / (c[hi] - c[lo])
        b = x[lo] - a * c[lo]
        if a and np.abs(a * c + b - x).max() <= COPY_ERROR:
            return n, float(a), float(b)
    return None


def _random(x, rng):
    """Whether x changes, when it changes, about as much as it differs between any two steps."""
    d = np.abs(np.diff(x))
    return len(np.unique(x)) > 1000 and d[d > 0].mean() > 0.6 * np.abs(rng.permutation(x) - x).mean()


def _raw(v, kind, values):
    """What a column holds, in its own units, from its (T,) uint32 record words."""
    if kind == "fx":
        return v.view(np.int32) / 4096
    if kind == "hi":
        return (v >> 16).astype(np.uint16).view(np.int16).astype(np.float64)
    if kind == "lo":
        return (v & 0xFFFF).astype(np.float64)
    return np.searchsorted(np.asarray(values, np.uint32), v).astype(np.float64)


def word_values(records, columns):
    """(T, len(columns)) float32: one object's learned columns, each scaled to mean 0 and spread 1 over
    the races they were found from, out of its (T, words) uint32 records."""
    out = np.zeros((len(records), len(columns)), np.float32)
    for k, c in enumerate(columns):
        out[:, k] = (
            _raw(np.ascontiguousarray(records[:, c[0] // 4]), c[1], c[4] if c[1] == "ptr" else None) - c[2]
        ) / c[3]
    return out


def word_raw(value, column):
    """What a learned column's value stands for, in the column's own units."""
    return float(value) * column[3] + column[2]


def word_write(current, raw, kind):
    """The record word to write for what a column of `kind` holds, keeping what the column does not."""
    if kind == "fx":
        return round(raw * 4096) & 0xFFFFFFFF
    if kind == "hi":
        return (current & 0xFFFF) | ((round(raw) & 0xFFFF) << 16)
    if kind == "lo":
        return (current & 0xFFFF0000) | (round(raw) & 0xFFFF)
    raise ValueError("pointers are learned, never written")


def object_features(objects, columns, width):
    """(T, n, len(OBJECT_COLUMNS) + width) float32 from (T, n, words) uint32 records."""
    T, n = objects.shape[:2]
    s = objects.view(np.int32)
    out = np.zeros((T, n, len(OBJECT_COLUMNS) + width), np.float32)
    for j, name in enumerate(("vx", "vy", "vz")):
        out[..., j] = np.clip(s[..., OBJECT_BASE[name] // 4] / 4096, -MAX_SPEED, MAX_SPEED)
    rot = (objects[..., OBJECT_ROT_Y // 4] >> 16).astype(np.float64) * (2 * np.pi / 65536)
    out[..., 3], out[..., 4] = np.sin(rot), np.cos(rot)
    out[..., 5] = objects[..., OBJECT_COUNTER // 4]
    out[..., 6] = objects[..., (OBJECT_STATE - 2) // 4] >> 16
    for i, cols in enumerate(columns):
        if cols:
            out[:, i, len(OBJECT_COLUMNS) : len(OBJECT_COLUMNS) + len(cols)] = word_values(objects[:, i], cols)
    return out


def _known(objects):
    """(T, n, 3 + len(OBJECT_COLUMNS)): what an object row holds besides its words: x, y, z, then those."""
    xyz = np.stack([objects.view(np.int32)[..., OBJECT_BASE[n] // 4] / 4096 for n in "xyz"], -1)
    return np.concatenate([xyz, object_features(objects, [[]] * objects.shape[1], 0)], -1)


def kart_columns(h, bits):
    """The cache's kart array of one race file: KART_FIELDS, the up direction, then each state bit."""
    flags = h["kart_flags"][:].astype(np.int64)
    cols = [h["kart"][:], h["kart_extra"][:]]
    cols += [((flags[..., j] >> b) & 1)[..., None].astype(np.float32) for _, j, b in bits]
    return np.concatenate(cols, -1).astype(np.float32)


def box_rows(h, words, width):
    """The cache's box array of one race file: its item boxes, then its course objects, each with the
    box columns and the object columns (item boxes have zeros there)."""
    boxes = h["item_boxes"][:]
    objects = h["objects"][:]
    T, nb, no = len(boxes), boxes.shape[1], objects.shape[1]
    extra = len(OBJECT_COLUMNS) + width
    out = np.zeros((T, nb + no, len(ITEM_BOX_FIELDS) + extra), np.float32)
    out[:, :nb, : len(ITEM_BOX_FIELDS)] = boxes
    out[:, nb:, 0] = 1.0  # present: never taken
    out[:, nb:, 1] = 128.0  # respawn: full
    for j, name in enumerate(("x", "y", "z")):
        out[:, nb:, 2 + j] = objects.view(np.int32)[..., OBJECT_BASE[name] // 4] / 4096
    out[:, nb:, len(ITEM_BOX_FIELDS) :] = object_features(objects, words, width)
    return out


def find(files, sample=SAMPLE_RACES):
    """The course's state spec and how to make its columns, from up to `sample` of its race files:
    a dict for meta.json (spec, kart_fields, item_box_fields, item_boxes, objects)."""
    import h5py

    picks = [files[int(i)] for i in np.linspace(0, len(files) - 1, min(sample, len(files)))]
    flags, floors, xz, objects = [], [], [], []
    with h5py.File(picks[0], "r") as h:
        ids = json.loads(h.attrs["object_ids"])
        sizes = json.loads(h.attrs["object_sizes"])
        nb = h["item_boxes"].shape[1]
    col = {n: i for i, n in enumerate(KART_FIELDS)}
    for f in picks:
        with h5py.File(f, "r") as h:
            k = h["kart"][:]
            flags.append(h["kart_flags"][:])
            floors.append(k[..., col["floor"]].ravel())
            calm = (k[..., col["falling"]] == 0) & (k[..., col["rescue"]] == 0)
            xz.append(k[..., [col["x"], col["z"]]][calm])
            objects.append(h["objects"][:])
    bits = _bits(np.concatenate(flags))
    values, counts = np.unique(np.concatenate(floors), return_counts=True)
    floor = sorted({0.0, *values[counts >= FLOOR_SHARE * counts.sum()].tolist()})
    records = np.concatenate(objects)
    words, copies = _word_columns(records, sizes, _known(records))
    width = max([len(w) for w in words] + [0])
    lo, hi = np.concatenate(xz).min(0), np.concatenate(xz).max(0)
    pad = 0.1 * (hi - lo) + 100.0
    extent = (
        float(lo[0] - pad[0]),
        float(lo[1] - pad[1]),
        float(hi[0] - lo[0] + 2 * pad[0]),
        float(hi[1] - lo[1] + 2 * pad[1]),
    )
    # jump thresholds per continuous box column, from the sampled changes of every row
    changes = []
    for f in picks:
        with h5py.File(f, "r") as h:
            b = box_rows(h, words, width)
        changes.append(np.abs(np.diff(b[:, :, 1:], axis=0)).reshape(-1, b.shape[-1] - 1))
    changes = np.concatenate(changes)
    jump = []
    for c in changes.T:
        nz = c[c > 1e-6]
        jump.append(float(JUMP_SCALE * np.percentile(nz, 90)) if len(nz) else 1e9)
    categorical = [(n, (tuple(floor) if n == "floor" else c)) for n, c in CATEGORICAL.items()]
    categorical += [(n, (0, 1)) for n, _, _ in bits]
    spec = Spec(
        continuous=(*CONTINUOUS, *UP),
        categorical=tuple(categorical),
        box_continuous=len(ITEM_BOX_FIELDS) - 1 + len(OBJECT_COLUMNS) + width,
        object_rows=len(ids),
        box_jump=tuple(jump),
        map_extent=extent,
    )
    names = [f"word_{i}" for i in range(width)]
    return dict(
        spec=spec.to_meta(),
        kart_fields=[*KART_FIELDS, *UP, *(n for n, _, _ in bits)],
        item_box_fields=[*ITEM_BOX_FIELDS, *OBJECT_COLUMNS, *names],
        item_boxes=nb + len(ids),
        objects=dict(item_box_rows=nb, ids=ids, sizes=sizes, words=words, copies=copies, width=width, bits=bits),
    )
