"""Collect races: the true race with the bot driving all 8 karts, then one view replay per kart
and one with the free camera.

    uv run python -m recorder.record --out /path/to/races --races 1 --seed 0
    uv run python -m recorder.record --out /path/to/races --races 1000 --state-only

Stage 1 (the true race) runs the bot on every kart from the savestate, every 4 frames reading the
state and setting each kart's keys, until every kart has finished or --max-frames. With
Emu.every_kart_finishes, every kart races to its own finish and the race ends when the last one
crosses; the bot keeps driving finished karts until then, so every kart's keys are known. For a
share of item pickups (--forced-items) the collector picks the item itself, from the single items. Stage 2
replays the same keys and item picks once per kart, in parallel, with the view on that kart
(Emu.follow), and once more with the free camera (recorder.freecam, Emu.free_camera) and no HUD, and
saves each top screen and camera every step. Replays are not byte-identical to
the true race (the game does some per-kart work only for karts the camera sees), and with every
kart on recorded keys a small difference can grow (a kart falls in one run and not in the
other). So stage 1 saves a savestate every SYNC_STEPS steps, and each replay loads it, keeping
its own camera, which bounds any difference to SYNC_STEPS steps. Each race goes to one HDF5 file
(recorder/README.md). Set SDL_ASSERT=always_ignore for long runs.

--noclip-views N also replays each race N times with a camera flying anywhere over the course
(recorder.freecam.NoClipCamera), into noclip_<seed>.h5. A race already in --out gets only that file, replayed
from the race file; when a replay departs from it, which few do, the true race runs again for savestates
and must come out identical. --existing adds these views to the races of --out and records no new race.
"""

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
from desmume.mkds import mkds

from recorder.addresses import (
    DRIVER,
    GAME_BITS,
    ITEM_CONFIGS,
    ITEM_HELD,
    ITEM_HELD_COUNT,
    ITEM_NONE,
    ITEM_ROULETTE,
    ITEM_STATUS_PTR,
    ITEM_STATUS_SIZE,
    MAIN,
)
from recorder.bot.driver import ACTION_KEYS, MODES, Driver, Style
from recorder.bot.track import Track
from recorder.camera import CAMERA_FIELDS, read_camera
from recorder.collision import Surfaces
from recorder.emu import Emu, driver_positions, fx
from recorder.freecam import MODES as FREE_CAMERA_MODES
from recorder.freecam import NOCLIP_MODES, FreeCamera, NoClipCamera
from recorder.state import (
    ITEM_BOX_FIELDS,
    ITEM_FIELDS,
    KART_EXTRA_FIELDS,
    KART_FIELDS,
    KART_FLAG_FIELDS,
    RACE_FIELDS,
    StateReader,
)
from recorder.tracks import course_info
from recorder.tracks import track as track_info

CAMERA_SIZE = ctypes.sizeof(mkds.struct_camera_t)

# 2: the pressed keys are written with the held keys (so R hops and drifts), the bot drifts
# through corners, the state has drift_swings, and races with views add the free camera as a
# ninth view. Races without the attribute are version 1.
# 3: two good drivers per race (Style.clean) on karts drawn at random (attribute clean_drivers).
# 4: replays keyed to the race's ticks (no lag drift between views), the ticks of every step, the
# item boxes' state, and re-collection of existing races from their keys (--source).
COLLECTOR_VERSION = 4
FRAMES_PER_STEP = 4
STEPS_PER_SECOND = 60 // FRAMES_PER_STEP
KARTS = 8
# One view per kart, then the free camera (recorder.freecam), drawn without the HUD.
FREE_VIEW = KARTS
VIEWS = KARTS + 1  # a race file's views; the no-clip ones are replayed as views from this one on
SYNC_STEPS = 10  # the true race saves its state this often (0.67 s), for replays to reload
SYNC_THRESHOLD = 3.0  # a replay reloads when a kart is this far from the true race (game units)
MAX_STEP_FRAMES = 2 * FRAMES_PER_STEP  # a replay step waits this long at most for its ticks
# DeSmuME runs one emulator per process, so the true race and each replay run in a fresh worker
# process. A worker that dies (an emulator crash) leaves the pool waiting forever: past this, the
# race is dropped and the pool replaced. A true race or a replay takes a few minutes.
TASK_TIMEOUT_S = 1800
KEEP_FREE_MEMORY = 100  # GB: a collector starts no race with less available (wait_for_room)
# The bot's modes, weighted for whole races: mostly racing, so races finish, with some of
# everything else (kart-wm's 60 s clips use 20% wrong way and 20% wander).
RACE_MODE_MIX = np.array([0.70, 0.05, 0.10, 0.08, 0.07, 0.0])
# Karts per race with Style.clean (a good driver, the pace of the game's CPU drivers) in place of
# a varied style. With varied styles alone, 1 kart in 20 finishes under 90 s on Yoshi Falls.
CLEAN_DRIVERS = 2
# Items the collector may pick: the single items. Triple items come with trailing instances
# the game creates at the pickup, so they only come from the roulette.
FORCED_ITEMS = (0, 1, 2, 3, 4, 6, 7, 8, 12, 13, 14, 15, 16)
TRIPLE_COUNT = {5: 3, 9: 3, 10: 3, 11: 3}
KEY_BITS = {
    "up": GAME_BITS["A"],
    "down": GAME_BITS["B"],
    "left": GAME_BITS["LEFT"],
    "right": GAME_BITS["RIGHT"],
    "drift": GAME_BITS["R"],
    "item": GAME_BITS["L"],
}
COL = {n: i for i, n in enumerate(KART_FIELDS)}
EXTRA = ("kart_extra", "kart_flags", "objects")  # state arrays beyond the original five (recorder.fields)


def to_bits(keys):
    return sum(KEY_BITS[ACTION_KEYS[i]] for i, held in enumerate(keys) if held)


def force_item(e, status, config):
    """Make the kart hold item `config` (an addresses.ITEM_CONFIGS id) in place of its roulette's."""
    for off in (0x10, ITEM_HELD):  # slotItemConfigId and itemSlot.itemConfigId
        e.emu.memory.write_long(status + off, config)
    e.emu.memory.write_long(status + ITEM_HELD_COUNT, TRIPLE_COUNT.get(config, 1))


def run_step(e, drive, forced, render_last):
    """Apply one step's keys and item picks, then run its 4 frames."""
    if forced:
        items = e.emu.memory.unsigned.read_long(ITEM_STATUS_PTR)
        for k, config in forced:
            force_item(e, items + k * ITEM_STATUS_SIZE, config)
    e.drive(drive)
    for i in range(FRAMES_PER_STEP):
        if not (render_last and i == FRAMES_PER_STEP - 1):
            e.emu.skip_next_frame()
        e.step()


def true_race(args, seed, sync_dir=None):
    """The true race of `seed`: the bot drives, or with args.source, the keys and item picks of the
    race file race_<seed>.h5 in that folder (its re-simulated kart state must equal the file's)."""
    e = Emu(args.rom)
    e.load(args.state)
    e.step()
    reader = StateReader(e)
    source = None
    if getattr(args, "source", None):
        with h5py.File(Path(args.source) / f"race_{seed:06d}.h5", "r") as h:
            source = dict(
                keys=h["keys"][:],
                forced=h["item_forced"][:],
                mode=h["mode"][:],
                kart=h["kart"][:],
                styles=json.loads(h.attrs["bot_styles"]),
                clean=json.loads(h.attrs["clean_drivers"]),
            )
    else:
        track = Track.from_rom(args.rom, args.track)
        rng = np.random.default_rng(seed)
        styles = [Style.sample(rng, mode_mix=RACE_MODE_MIX, items=True) for _ in range(KARTS)]
        # A few good drivers per race, on karts drawn at random, so good driving belongs to no kart.
        clean = sorted(int(k) for k in rng.choice(KARTS, CLEAN_DRIVERS, replace=False))
        for k in clean:
            styles[k] = Style.clean(rng, items=True)
        drivers = [Driver(track, styles[k], np.random.default_rng([seed, k]), STEPS_PER_SECOND) for k in range(KARTS)]
    read = e.emu.memory.unsigned.read_long
    base = e.drivers_base()
    rec = {k: [] for k in ("kart", "race", "leaderboard", "items", "item_boxes", "keys", "drive", "ticks", *EXTRA)}
    forced_events, modes = [], []
    roulette = np.zeros(KARTS, int)
    for t in range(args.max_frames // FRAMES_PER_STEP if source is None else len(source["keys"])):
        s = reader.read()
        if source is not None:
            bits = source["keys"][t].astype(np.uint16)
            forced = [(int(k), int(source["forced"][t, k])) for k in np.flatnonzero(source["forced"][t] >= 0)]
            modes.append(source["mode"][t])
        else:
            bits = np.zeros(KARTS, np.uint16)
            for k in range(KARTS):
                d = e.struct(mkds.struct_driver_t, base + k * DRIVER)
                kart = dict(
                    location=s["kart"][k, :3].copy(),
                    forward=fx(d.direction).astype(np.float32),
                    speed=float(s["kart"][k, COL["speed"]]),
                    heading=2 * np.arctan2(s["kart"][k, COL["qy"]], s["kart"][k, COL["qw"]]),
                    up=s["kart_extra"][k, :3],
                )
                bits[k] = to_bits(drivers[k].act(kart, t))
            items = read(ITEM_STATUS_PTR)
            forced = []
            for k in range(KARTS):
                status = items + k * ITEM_STATUS_SIZE
                now = read(status + ITEM_ROULETTE)
                picked = roulette[k] != 0 and now == 0 and read(status + ITEM_HELD) != ITEM_NONE
                if picked and rng.random() < args.forced_items:
                    forced.append((k, int(rng.choice(FORCED_ITEMS))))
                roulette[k] = now
            modes.append([drivers[k].mode for k in range(KARTS)])
        over = s["race"][RACE_FIELDS.index("finished_count")] >= KARTS
        for name in ("kart", "race", "leaderboard", "items", "item_boxes", *EXTRA):
            rec[name].append(s[name])
        rec["drive"].append(bits)
        if over or (source is not None and t == len(source["keys"]) - 1):
            rec["keys"].append(np.zeros(KARTS, np.uint16))
            rec["ticks"].append((-1, 0))
            break
        forced_events += [(t, k, c) for k, c in forced]
        if sync_dir is not None and t % SYNC_STEPS == 0:
            e.save(Path(sync_dir) / f"sync_{t:06d}.dst")
        # The bot's keys, not the input unit's: the game edits the unit within the frame (it drops
        # the item key once the item is used).
        e.ticks = []
        run_step(e, {k: int(bits[k]) for k in range(KARTS)}, forced, render_last=False)
        rec["keys"].append(bits)
        rec["ticks"].append((e.ticks[0] if e.ticks else -1, len(e.ticks)))
    e.close()
    out = {k: np.array(v) for k, v in rec.items()}
    out["ticks"] = out["ticks"].astype(np.int32)
    out["mode"] = np.array(modes, np.uint8)
    out["forced_events"] = np.array(forced_events, np.int32).reshape(-1, 3)
    out["forced"] = np.full((len(out["kart"]), KARTS), -1, np.int8)
    for t, k, c in out["forced_events"]:
        out["forced"][t, k] = c
    if source is not None:
        out["styles"], out["clean"] = source["styles"], source["clean"]
        n = min(len(out["kart"]), len(source["kart"]))
        same_length = len(out["kart"]) == len(source["kart"])
        out["resim_difference"] = (
            float(np.abs(out["kart"][:n] - source["kart"][:n]).max()) if same_length else float("inf")
        )
    else:
        out["styles"] = [st.to_dict() for st in styles]
        out["clean"] = clean
    out["characters"], out["kart_models"] = reader.characters, reader.karts
    out["item_types"] = reader.item_types
    out["item_box_positions"] = reader.item_box_positions
    out["object_ids"], out["object_sizes"] = reader.object_ids, reader.object_sizes
    return out


def replay_step(e, drive, forced, ticks):
    """Run one step of a replay: until the true race's ticks of the step (first, count) are done,
    drawing every frame (the last one drawn is the step's frame), or 4 frames for a step without
    ticks. Returns the frames beyond 4 (lag frames)."""
    first, n = int(ticks[0]), int(ticks[1])
    if forced:
        items = e.emu.memory.unsigned.read_long(ITEM_STATUS_PTR)
        for k, config in forced:
            force_item(e, items + k * ITEM_STATUS_SIZE, config)
    e.drive(drive)
    if n == 0:
        for i in range(FRAMES_PER_STEP):
            if i < FRAMES_PER_STEP - 1:
                e.emu.skip_next_frame()
            e.step()
        return 0
    for frames in range(1, MAX_STEP_FRAMES + 1):
        e.step()
        if e.last_tick is not None and e.last_tick >= first + n - 1:
            break
    return max(0, frames - n)


def kart_poses(e, base):
    """Positions (8, 3) and forward vectors (8, 3) of the karts."""
    ds = [e.struct(mkds.struct_driver_t, base + j * DRIVER) for j in range(KARTS)]
    return np.array([fx(d.position) for d in ds]), np.array([fx(d.direction) for d in ds])


def view_replay(job):
    """Replay a recorded race with view k: kart k's chase camera, or without the HUD the free camera for
    FREE_VIEW and a no-clip camera from VIEWS on. Returns (k, frames path, kart positions, cameras, free
    camera modes or None). The camera recorded at step t is the one its frame was drawn with. With
    args.no_savestates there is nothing to reload: it returns None once the replay departs from the true race."""
    k, seed, hud_until, args, plan_path, tmp = job
    plan = np.load(plan_path)
    drive, events, ticks, truth = plan["drive"], plan["forced_events"], plan["ticks"], plan["positions"]
    T = len(drive)
    free = k >= FREE_VIEW
    e = Emu(args.rom)
    e.follow(None if free else k)
    # Keys by tick, as the true race applied them: a lag frame in this view only delays it.
    e.tick_keys = {int(first) + j: drive[t] for t, (first, n) in enumerate(ticks) for j in range(int(n))}
    e.load(args.state)
    base = e.drivers_base()
    modes = None
    if free:
        e.show_hud(False)
        track, rng = Track.from_rom(args.rom, args.track), np.random.default_rng([seed, k])
        if k == FREE_VIEW:
            path_maker = FreeCamera(track, rng, STEPS_PER_SECOND)
        else:
            path_maker = NoClipCamera(track, Surfaces.from_rom(args.rom, args.track), rng, STEPS_PER_SECOND)
        modes = np.zeros(T, np.uint8)

        def aim(t):
            eye, target, modes[t] = path_maker.step(*kart_poses(e, base))
            e.free_camera = (eye, target)

        aim(0)
    e.step()
    path = Path(tmp) / f"view{k}.npy"
    frames = np.lib.format.open_memmap(path, "w+", np.uint8, (T, 192, 256, 3))
    pos = np.zeros((T, KARTS, 3), np.float32)
    cams = np.zeros((T, len(CAMERA_FIELDS)), np.float32)
    by_step = {}
    for t, kk, c in events:
        by_step.setdefault(int(t), []).append((int(kk), int(c)))
    lag = reloads = 0
    for t in range(T):
        frames[t] = np.asarray(e.top())
        cams[t] = read_camera(e)
        pos[t] = driver_positions(e.ram[base - MAIN : base - MAIN + KARTS * DRIVER])
        # Kart physics depends a little on what the camera draws. A replay reloads the true race's
        # state only when it has departed from it: a savestate carries the true race camera's
        # camera-dependent state, and loading it into a replay that is on track can itself send a
        # kart off (a size animation feeds its collisions).
        sync = Path(tmp) / f"sync_{t:06d}.dst"
        off = np.abs(pos[t] - truth[t]).max() > SYNC_THRESHOLD
        if off and getattr(args, "no_savestates", False):
            e.close()
            return None
        if off and t > 0 and t < T - 1 and sync.exists():
            reloads += 1
            cam = e.u32(mkds.CAMERA_PTR_ADDR)
            camera = e.ram[cam - MAIN : cam - MAIN + CAMERA_SIZE].copy()
            e.load(sync)
            e.ram[cam - MAIN : cam - MAIN + CAMERA_SIZE] = camera
        if t < T - 1:
            if free:
                aim(t + 1)
            elif t + 1 == hud_until:
                e.show_hud(False)
            keys = {j: int(drive[t, j]) for j in range(KARTS)}
            lag += replay_step(e, keys, by_step.get(t, []), ticks[t])
    frames.flush()
    e.close()
    return k, str(path), pos, cams, modes, (lag, reloads)


def write_race(path, args, seed, race, views):
    T = len(race["kart"])
    with h5py.File(path, "w") as h:
        a = h.attrs
        a.update(
            collector_version=COLLECTOR_VERSION,
            track=args.track,
            course_id=track_info(args.track).course_id,
            cc=150,
            laps=course_info(args.rom, args.track)["laps"],
            steps_per_second=STEPS_PER_SECOND,
            frames_per_step=FRAMES_PER_STEP,
            savestate=str(args.state),
            seed=seed,
            forced_items=args.forced_items,
            characters=json.dumps(race["characters"]),
            kart_models=json.dumps(race["kart_models"]),
            bot_styles=json.dumps(race["styles"]),
            bot_modes=json.dumps(MODES),
            clean_drivers=json.dumps(race["clean"]),
            kart_fields=json.dumps(KART_FIELDS),
            race_fields=json.dumps(RACE_FIELDS),
            item_fields=json.dumps(ITEM_FIELDS),
            camera_fields=json.dumps(CAMERA_FIELDS),
            item_types=json.dumps([mkds.MKDSItem__enumvalues[int(t)] for t in race["item_types"]]),
            item_configs=json.dumps(ITEM_CONFIGS),
            key_bits=json.dumps(GAME_BITS),
            floor_types=json.dumps(mkds.DriverCollisionType__enumvalues),
            hit_reactions=json.dumps(mkds.DriverCollisionReaction__enumvalues),
            item_box_fields=json.dumps(ITEM_BOX_FIELDS),
            item_box_positions=json.dumps(np.round(race["item_box_positions"], 2).tolist()),
            kart_extra_fields=json.dumps(KART_EXTRA_FIELDS),
            kart_flag_fields=json.dumps(KART_FLAG_FIELDS),
            object_ids=json.dumps(race["object_ids"].tolist()),
            object_sizes=json.dumps(race["object_sizes"].tolist()),
        )
        if "resim_difference" in race:
            a.update(source=str(args.source), resim_difference=race["resim_difference"])
        gz = dict(compression="gzip", compression_opts=4)
        for name, dtype in (
            ("keys", np.uint16),
            ("kart", np.float32),
            ("race", np.float32),
            ("leaderboard", np.int8),
            ("items", np.float32),
            ("mode", np.uint8),
        ):
            h.create_dataset(name, data=race[name].astype(dtype), **gz)
        h.create_dataset("item_forced", data=race["forced"], **gz)
        h.create_dataset("item_boxes", data=race["item_boxes"].astype(np.float32), **gz)
        h.create_dataset("kart_extra", data=race["kart_extra"].astype(np.float32), **gz)
        h.create_dataset("kart_flags", data=race["kart_flags"].astype(np.uint32), **gz)
        # Each map object's record as words (recorder.fields: map objects), zero past its size.
        h.create_dataset("objects", data=race["objects"].astype(np.uint32), chunks=True, **gz)
        h.create_dataset("ticks", data=race["ticks"], **gz)
        if views is not None:
            frames = h.create_dataset(
                "frames", (T, VIEWS, 192, 256, 3), np.uint8, chunks=(min(64, T), 1, 192, 256, 3), **gz
            )
            cams = np.zeros((T, VIEWS, len(CAMERA_FIELDS)), np.float32)
            gap = np.zeros(VIEWS, np.float32)
            lag = np.zeros(VIEWS, np.int32)
            reloads = np.zeros(VIEWS, np.int32)
            for k, fpath, pos, cam, modes, (lag_frames, n_reloads) in views:
                lag[k], reloads[k] = lag_frames, n_reloads
                frames[:, k] = np.load(fpath, mmap_mode="r")
                cams[:, k] = cam
                gap[k] = np.abs(pos - race["kart"][:, :, :3]).max()
                os.remove(fpath)
                if modes is not None:
                    h.create_dataset("free_camera_mode", data=modes, **gz)
            h.create_dataset("camera", data=cams, **gz)
            a["replay_max_position_difference"] = gap
            a["replay_lag_frames"] = lag
            a["replay_reloads"] = reloads
            a["views"] = json.dumps([f"kart {k}" for k in range(KARTS)] + ["free camera"])
            hud = np.zeros((T, VIEWS), bool)
            hud[: hud_until(race), :KARTS] = True
            h.create_dataset("hud_shown", data=hud, **gz)
            a["free_camera_modes"] = json.dumps(FREE_CAMERA_MODES)


def write_noclip(path, args, seed, race, views):
    """The no-clip views of a race, laid out as the race file's views, with nothing of the race itself."""
    T, N = len(race["kart"]), len(views)
    gz = dict(compression="gzip", compression_opts=4)
    with h5py.File(path, "w") as h:
        frames = h.create_dataset("frames", (T, N, 192, 256, 3), np.uint8, chunks=(min(64, T), 1, 192, 256, 3), **gz)
        cams, modes = np.zeros((T, N, len(CAMERA_FIELDS)), np.float32), np.zeros((T, N), np.uint8)
        gap, lag, reloads = np.zeros(N, np.float32), np.zeros(N, np.int32), np.zeros(N, np.int32)
        for i, (_, fpath, pos, cam, mode, (lag_frames, n_reloads)) in enumerate(views):
            frames[:, i] = np.load(fpath, mmap_mode="r")
            cams[:, i], modes[:, i] = cam, mode
            lag[i], reloads[i] = lag_frames, n_reloads
            gap[i] = np.abs(pos - race["kart"][:, :, :3]).max()
            os.remove(fpath)
        h.create_dataset("camera", data=cams, **gz)
        h.create_dataset("camera_mode", data=modes, **gz)
        h.attrs.update(
            collector_version=COLLECTOR_VERSION,
            track=args.track,
            seed=seed,
            steps_per_second=STEPS_PER_SECOND,
            camera_fields=json.dumps(CAMERA_FIELDS),
            camera_modes=json.dumps(NOCLIP_MODES),
            replay_max_position_difference=gap,
            replay_lag_frames=lag,
            replay_reloads=reloads,
        )


def hud_until(race):
    """The step from which the kart views are drawn without the HUD: when the player's kart (driver
    0) has finished. From then on the true race's 2 s savestates hold the player's finished HUD
    (its graphics and layout), and a replay that loads one draws a kart still racing with broken
    HUD graphics. The HUD only shows what the state holds (placing, lap, item)."""
    finished = race["kart"][:, 0, KART_FIELDS.index("finished")] > 0
    return int(np.argmax(finished)) if finished.any() else len(finished)


def recorded_race(path):
    """What replaying a race takes, from its file."""
    with h5py.File(path, "r") as h:
        race = {name: h[name][:] for name in ("kart", "race", "ticks")}
        race["drive"] = h["keys"][:].astype(np.uint16)
        forced = h["item_forced"][:]
    race["forced_events"] = np.array([(t, k, forced[t, k]) for t, k in np.argwhere(forced >= 0)], np.int32).reshape(
        -1, 3
    )
    return race


def wait_for_room(args):
    """Wait while the disk of --out, or the machine's memory, has less than --keep-free or KEEP_FREE_MEMORY left."""
    said = False
    while True:
        disk = shutil.disk_usage(args.out).free / 2**30
        with open("/proc/meminfo") as f:
            memory = next(int(line.split()[1]) / 2**20 for line in f if line.startswith("MemAvailable"))
        if disk >= args.keep_free and memory >= KEEP_FREE_MEMORY:
            return
        if not said:
            print(json.dumps(dict(waiting=True, disk_free_gb=round(disk), memory_free_gb=round(memory))), flush=True)
        said = True
        time.sleep(60)


def race_path(args, seed):
    return args.out / f"race_{seed:06d}.h5"


def noclip_path(args, seed):
    return args.out / f"noclip_{seed:06d}.h5"


def replay_views(args, seed, race, views, pool, tmp):
    """view_replay's results for `views`."""
    plan = Path(tmp) / "plan.npz"
    np.savez(
        plan,
        drive=race["drive"],
        forced_events=race["forced_events"],
        ticks=race["ticks"],
        positions=race["kart"][:, :, :3],
    )
    jobs = [(k, seed, hud_until(race), args, str(plan), tmp) for k in views]
    return pool.map_async(view_replay, jobs, chunksize=1).get(timeout=TASK_TIMEOUT_S)


def write_whole(path, write, *content):
    """Write a file as .h5.part and rename it when complete, so a file named .h5 is always a whole one."""
    part = path.with_suffix(".h5.part")
    write(part, *content)
    os.replace(part, path)


def collect_one(args, seed, pool):
    """Collect race `seed` into race_<seed>.h5, and its no-clip views into noclip_<seed>.h5; with a race
    file already there, only those views."""
    path, noclip = race_path(args, seed), noclip_path(args, seed)
    add = path.exists()
    extra = range(VIEWS, VIEWS + args.noclip_views)
    t0 = time.time()
    if args.state_only:
        race = pool.apply_async(true_race, (args, seed)).get(timeout=TASK_TIMEOUT_S)
        t1 = t2 = time.time()
        write_whole(path, write_race, args, seed, race, None)
    else:
        with tempfile.TemporaryDirectory(dir=args.out, prefix="tmp_") as tmp:
            using = lambda **kw: argparse.Namespace(**{**vars(args), **kw})
            views = [None]
            if add:
                race, t1 = recorded_race(path), t0
                views = replay_views(using(no_savestates=True), seed, race, extra, pool, tmp)
            if None in views:
                race = pool.apply_async(true_race, (using(source=args.out) if add else args, seed, tmp))
                race = race.get(timeout=TASK_TIMEOUT_S)
                if add and race["resim_difference"] != 0:
                    raise ValueError(f"{path} comes out {race['resim_difference']} units different: another savestate?")
                t1 = time.time()
                views = replay_views(args, seed, race, extra if add else range(VIEWS + len(extra)), pool, tmp)
            t2 = time.time()
            if not add:
                write_whole(path, write_race, args, seed, race, views[:VIEWS])
            if extra:
                write_whole(noclip, write_noclip, args, seed, race, views[-len(extra) :])
    t3 = time.time()
    finished = int(race["race"][-1, RACE_FIELDS.index("finished_count")])
    written = [f for f, new in ((path, not add), (noclip, bool(extra))) if new]
    return dict(
        file=" ".join(map(str, written)),
        steps=len(race["kart"]),
        finished=finished,
        true_race_s=round(t1 - t0, 1),
        views_s=round(t2 - t1, 1),
        write_s=round(t3 - t2, 1),
        size_mb=round(sum(f.stat().st_size for f in written) / 2**20, 1),
    )


def wanted(args, seed):
    """Whether race `seed` has anything left to record."""
    if race_path(args, seed).exists():
        return args.noclip_views > 0 and not noclip_path(args, seed).exists()
    # Re-collecting: only the races the source folder has.
    return not args.existing and (not args.source or (args.source / f"race_{seed:06d}.h5").exists())


def check_course(rom, state, name):
    """Stop unless the savestate is a race on the course `name` (recorder.tracks)."""
    e = Emu(rom)
    e.load(state)
    e.step()
    loaded = e.u32(mkds.COURSE_ID_ADDR) & 0xFF
    e.close()
    if loaded != track_info(name).course_id:
        raise SystemExit(f"{state} is a race on course {loaded}, not {name} (recorder.tracks)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rom", type=Path, default=Path("roms/mkds.nds"))
    p.add_argument("--track", default="yoshi_falls", help="the course (recorder.tracks)")
    p.add_argument("--state", type=Path, help="the VS race savestate (default: roms/<track>_vs.dst)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--races", type=int, default=1)
    p.add_argument("--seed", type=int, default=0, help="first race's seed; race i uses seed + i")
    p.add_argument("--state-only", action="store_true", help="stage 1 only, no views")
    p.add_argument("--forced-items", type=float, default=0.3, help="share of item pickups the collector picks")
    p.add_argument("--max-frames", type=int, default=14400, help="stop a race here if not every kart has finished")
    p.add_argument("--source", type=Path, help="re-collect the races of this folder from their keys and item picks")
    p.add_argument("--noclip-views", type=int, default=0, help="views per race from a camera flying over the course")
    p.add_argument("--existing", action="store_true", help="no new races: only add --noclip-views to those in --out")
    p.add_argument("--keep-free", type=float, default=50, help="GB: start no race with less free on --out's disk")
    args = p.parse_args()
    if args.existing and not args.noclip_views:
        p.error("--existing records nothing without --noclip-views")
    if args.state_only and args.noclip_views:
        p.error("--noclip-views go with races with views, not --state-only")
    args.state = args.state or Path(f"roms/{args.track}_vs.dst")
    check_course(args.rom, args.state, args.track)
    args.out.mkdir(parents=True, exist_ok=True)
    workers = 1 if args.state_only else args.noclip_views if args.existing else VIEWS + args.noclip_views
    new_pool = lambda: mp.get_context("spawn").Pool(workers, maxtasksperchild=1)
    pool = new_pool()
    try:
        for seed in range(args.seed, args.seed + args.races):
            if not wanted(args, seed):
                continue
            wait_for_room(args)
            try:
                print(json.dumps(collect_one(args, seed, pool)), flush=True)
            except Exception as err:  # noqa: BLE001 (one bad race must not stop a long run)
                print(json.dumps(dict(seed=seed, error=repr(err))), flush=True)
                traceback.print_exc()
                if isinstance(err, mp.TimeoutError):
                    pool.terminate()
                    pool = new_pool()
    finally:
        pool.close()


if __name__ == "__main__":
    main()
