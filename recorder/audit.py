"""Audit a folder of race files before using them (or before a long run): every check has a pass
threshold, and the report ends with the failed checks.

    uv run python -m recorder.audit /path/to/races --resim 2

Keys and their effects (all kart-steps of all races but those a cannon carries, which ignore the keys):
    drift_after_r_press     a press of R with left or right held, at speed, on the ground, not
                            hit: the kart is drifting within 3 steps
    drift_without_r_press   drifts that start with no press of R in the 3 steps before
    drift_without_r_held    drifting steps with R released for 2 steps or more, away from falls,
                            rescues and hits (the game keeps the drift's direction through those)
    steer_follows_keys      left alone (no right), not drifting, at speed: the kart turns left;
                            and the same for right
    a_speeds_up, b_slows    holding A alone speeds a slow kart up; holding B alone slows a
                            fast one down unless a boost is running
    item_lost_without_l     a held item gone with no item key pressed in the 5 steps before and
                            none of the game's own reasons: a fall or rescue, lightning, a Boo,
                            a hit, or the golden mushroom running out after its first use
State: finite, positions on the course, placings 1-8 with no repeat (the game's own placing
repeats for a step now and then as karts swap places), the leaderboard a permutation of the
karts, sizes within the squash and stretch the game animates. Race end: the finished count never decreases and each
race ends with all 8 karts finished or at the step cap.
Views: each kart sits low in the middle of its own view; replays stay near the true race; few
blank frames; the HUD shows exactly where hud_shown says (found in the kart views that draw it,
absent from the others and from the free camera), moves smoothly, has a kart in view most of the time,
and keeps the kart it orbits or trails near the middle of the screen.
Re-simulation (--resim N): N races run again from the savestate with only their recorded keys
and item picks must give the same kart state, step for step: a race file is self-contained.
(The game's AI is deterministic too, so this cannot show that it stays out; the key checks
above do: a kart moved by anything but its keys breaks them.)
"""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from recorder.camera import project
from recorder.fields import IN_CANNON, KART_FLAG_FIELDS

KARTS = 8
CAP_STEPS = 3600
GOLDEN_MUSHROOM = 13  # addresses.ITEM_CONFIGS
COURSE = dict(x=(-2700, 1800), z=(-1800, 1400), y=(300, 1400))  # Yoshi Falls, measured
COURSE_MARGIN = 600.0  # game units around another course's route: its road and what karts reach off it
_bounds = {}


def course_bounds(rom, track):
    """Where karts can be on a course: Yoshi Falls' measured box, else its CPU route's extent with a
    margin (recorder.bot.track)."""
    if track == "yoshi_falls":
        return COURSE
    if track not in _bounds:
        from recorder.bot.track import Track

        pts = Track.from_rom(rom, track).points[:, :3]
        lo, hi = pts.min(0) - COURSE_MARGIN, pts.max(0) + COURSE_MARGIN
        _bounds[track] = dict(x=(lo[0], hi[0]), y=(lo[1], hi[1]), z=(lo[2], hi[2]))
    return _bounds[track]


CHECKS = {  # name: (comparison, threshold)
    "drift_after_r_press": (">=", 0.85),
    "drift_without_r_press": ("<=", 0.02),
    "drift_without_r_held": ("<=", 0.02),
    "steer_follows_keys": (">=", 0.85),
    "a_speeds_up": (">=", 0.80),
    "b_slows": (">=", 0.80),
    "item_lost_without_l": ("<=", 0.05),
    "state_finite": (">=", 1.0),
    "positions_on_course": (">=", 0.999),
    "placings_valid": (">=", 0.99),
    "leaderboard_valid": (">=", 0.999),
    "scale_valid": (">=", 1.0),
    "finished_count_monotonic": (">=", 1.0),
    "race_ends_properly": (">=", 1.0),
    "own_kart_in_own_view": (">=", 0.95),
    "replay_max_position_difference": ("<=", 80.0),
    "blank_frames": ("<=", 0.01),
    "hud_detected_in_kart_views": (">=", 0.9),
    "free_camera_hud_frames": ("<=", 0.0),
    "hud_in_frames_marked_hidden": ("<=", 0.0),
    "free_camera_max_step": ("<=", 150.0),
    "pickup_at_present_box": (">=", 0.95),
    "resim_identical_to_source": (">=", 1.0),
    "free_camera_kart_in_view": (">=", 0.60),
    "free_camera_followed_kart_centred": (">=", 0.70),
    "resim_identical": (">=", 1.0),
    "noclip_steps_match": (">=", 1.0),
    "noclip_replay_max_position_difference": ("<=", 80.0),
    "noclip_blank_frames": ("<=", 0.05),  # it may look at an empty sky
}


def onsets(on):
    return on[1:] & ~on[:-1]


def audit_file(path, rom="roms/mkds.nds"):
    c = Counter()
    m = {}
    with h5py.File(path, "r") as h:
        a = h.attrs
        track_name = str(a.get("track", "yoshi_falls"))
        bounds = course_bounds(rom, track_name)
        bits = json.loads(a["key_bits"])
        cols = {n: i for i, n in enumerate(json.loads(a["kart_fields"]))}
        keys, kart, race, board = h["keys"][:], h["kart"][:], h["race"][:], h["leaderboard"][:]
        boxes = h["item_boxes"][:] if "item_boxes" in h else None
        carried = np.zeros(keys.shape, bool)
        if "kart_flags" in h:
            word, bit = IN_CANNON
            carried = (h["kart_flags"][..., KART_FLAG_FIELDS.index(word)] >> bit) & 1 > 0
        if "resim_difference" in a:
            m["resim_difference_to_source"] = float(a["resim_difference"])
        if "replay_lag_frames" in a:
            m["replay_lag_frames_max"] = float(np.max(a["replay_lag_frames"]))
        has_views = "frames" in h
        if has_views:
            cams = h["camera"][:]
            T = len(kart)
            sample = np.arange(5, T, max(1, T // 40))
            frames = h["frames"][sample]
            m["replay_max_position_difference"] = float(np.max(a["replay_max_position_difference"]))
            free_modes = h["free_camera_mode"][:] if "free_camera_mode" in h else None
            hud = h["hud_shown"][:][sample] if "hud_shown" in h else None
            free_names = json.loads(a["free_camera_modes"]) if free_modes is not None else None
    col = lambda n: kart[..., cols[n]]
    T = len(kart)
    held = lambda b: (keys & bits[b]) > 0
    R, L, A, B, LEFT, RIGHT = (held(b) for b in ("R", "L", "A", "B", "LEFT", "RIGHT"))
    speed, drift = col("speed"), col("drift") != 0
    calm = (col("falling") == 0) & (col("rescue") == 0) & (col("hit") == 0) & ~carried
    # Keys at step t act on the step from t to t + 1.
    press = np.zeros_like(R)
    press[1:] = R[1:] & ~R[:-1]
    for t, k in np.argwhere(press[:-3] & (LEFT[:-3] ^ RIGHT[:-3]) & (speed[:-3] > 4) & calm[:-3]):
        c["r_press"] += 1
        c["r_press_drift"] += bool(drift[t + 1 : t + 4, k].any())
    starts = np.argwhere(onsets(drift)) + [1, 0]
    for t, k in starts:
        c["drift_start"] += 1
        c["drift_start_no_press"] += not press[max(0, t - 3) : t + 1, k].any()
    released2 = np.zeros_like(R)
    released2[2:] = ~R[1:-1] & ~R[:-2]
    c["drift_steps"] += int((drift & calm).sum())
    c["drift_steps_released"] += int((drift & calm & released2).sum())
    yaw = np.arctan2(col("qy"), col("qw")) * 2  # rotation about the vertical axis
    dyaw = np.angle(np.exp(1j * (yaw[1:] - yaw[:-1])))
    ok = (speed[:-1] > 3) & ~drift[:-1] & ~drift[1:] & calm[:-1] & calm[1:]
    for keyset, sign in ((LEFT & ~RIGHT, 1), (RIGHT & ~LEFT, -1)):
        sel = keyset[:-1] & ok
        turned = np.sign(dyaw[sel])
        c["steer"] += int(sel.sum())
        c["steer_side"] += int((turned == sign).sum())
    dv = speed[1:] - speed[:-1]
    sel = A[:-1] & ~B[:-1] & (speed[:-1] < 4) & (speed[:-1] > 0) & calm[:-1] & calm[1:]
    c["a_slow"] += int(sel.sum())
    c["a_faster"] += int((dv[sel] > 0).sum())
    boosting = (col("boost") > 0) | (col("mushroom") > 0) | (col("star") > 0)
    sel = B[:-1] & ~A[:-1] & (speed[:-1] > 4) & calm[:-1] & calm[1:] & ~boosting[:-1] & ~boosting[1:]
    c["b_fast"] += int(sel.sum())
    c["b_slower"] += int((dv[sel] < 0).sum())
    item = col("item").astype(int)
    lost = (item[:-1] != 19) & (item[1:] == 19) & (col("roulette")[:-1] == 0)
    shrink, boo, hit = col("shrink"), col("boo"), col("hit")
    away = (col("falling") > 0) | (col("rescue") > 0)
    for t, k in np.argwhere(lost):
        if L[max(0, t - 4) : t + 1, k].any():
            c["item_lost"] += 1
            continue
        game = (
            away[t : t + 2, k].any()
            or shrink[t + 1, k] > shrink[t, k]
            or (boo[t + 1] > boo[t]).any()
            or hit[t : t + 2, k].any()
            or item[t, k] == GOLDEN_MUSHROOM
        )
        c["item_lost"] += not game
        c["item_lost_no_l"] += not game
    if boxes is not None:
        # Every pickup (a roulette starting) is next to a box that was there the step before.
        rou = col("roulette")
        for t, k in np.argwhere((rou[1:] > 0) & (rou[:-1] == 0)) + [1, 0]:
            d = np.linalg.norm(boxes[t - 1, :, 2:5] - kart[t, k, [cols["x"], cols["y"], cols["z"]]], axis=1)
            j = int(d.argmin())
            c["pickups"] += 1
            c["pickup_at_box"] += bool(d[j] < 60 and boxes[t - 1, j, 0] > 0)
    # State.
    c["state_values"] += kart.size
    c["state_finite"] += int(np.isfinite(kart).sum())
    x, y, z = col("x"), col("y"), col("z")
    b = bounds
    on = (x > b["x"][0]) & (x < b["x"][1]) & (z > b["z"][0]) & (z < b["z"][1]) & (y > b["y"][0]) & (y < b["y"][1])
    c["kart_steps"] += on.size
    c["on_course"] += int(on.sum())
    place = col("place").astype(int)
    c["place_ok"] += int(np.all(np.sort(place, axis=1) == np.arange(1, 9), axis=1).sum())
    c["board_ok"] += int(np.all(np.sort(board, axis=1) == np.arange(8), axis=1).sum())
    c["steps"] += T
    scale = kart[..., cols["scale_x"] : cols["scale_z"] + 1]
    c["scale_values"] += scale.size
    c["scale_ok"] += int(((scale > 0.3) & (scale < 2.0)).sum())
    fc = race[:, 2]
    c["races"] += 1
    c["monotonic"] += bool(np.all(np.diff(fc) >= 0))
    c["ends_properly"] += bool(fc[-1] >= KARTS or T >= CAP_STEPS)
    if has_views:
        # Own kart low in the middle of its own view.
        for k in range(KARTS):
            for t in range(0, T, 10):
                xy, zz = project(cams[t, k], kart[t, k : k + 1, :3])
                c["own"] += 1
                c["own_ok"] += bool(zz[0] > 0 and 64 < xy[0, 0] < 192 and 96 < xy[0, 1] < 192)
        flat = frames.reshape(len(sample), frames.shape[1], -1).std(axis=-1)
        c["frames"] += flat.size
        c["blank"] += int((flat < 6).sum())
        if free_modes is not None:
            # The HUD's item box (top left), learned from the views of karts still racing (a
            # finished kart's HUD has no item box): the pixels that match their median in at
            # least 70% of those frames are the box. A frame shows the HUD when nearly all match.
            racing = (kart[sample][:, :, cols["finished"]] == 0) & (flat[:, :KARTS] >= 6)
            if hud is not None:
                racing &= hud[:, :KARTS]
            box = frames[:, :KARTS, :40, :40][racing].astype(np.float32)
            template = np.median(box, axis=0)
            # its bright outline only: the inside shows the held item, or black
            outline = ((np.abs(box - template).max(axis=-1) < 12).mean(axis=0) > 0.7) & (template.max(axis=-1) > 150)

            def hud_shown(f):
                return (np.abs(f.astype(np.float32) - template).max(axis=-1)[..., outline] < 12).mean(axis=-1) > 0.8

            c["kart_frames"] += len(box)
            c["free_frames"] += len(sample)
            if outline.sum() > 20:  # else the box could not be learned: counts as not detected
                c["kart_hud"] += int(hud_shown(box).sum())
                c["free_hud"] += int(hud_shown(frames[:, KARTS, :40, :40]).sum())
                if hud is not None:
                    hidden = frames[:, :KARTS, :40, :40][~hud[:, :KARTS]]
                    c["hidden_frames"] += len(hidden)
                    c["hidden_hud"] += int(hud_shown(hidden).sum()) if len(hidden) else 0
            eye = cams[:, KARTS, :3]
            m["free_camera_max_step"] = float(np.linalg.norm(np.diff(eye, axis=0), axis=1).max())
            for t in range(0, T, 5):
                xy, zz = project(cams[t, KARTS], kart[t, :, :3])
                inside = (
                    (zz > 0) & (zz < 1500) & (xy[:, 0] >= 0) & (xy[:, 0] < 256) & (xy[:, 1] >= 0) & (xy[:, 1] < 192)
                )
                c["free_steps"] += 1
                c["free_kart_in_view"] += bool(inside.any())
                if free_names[free_modes[t]] in ("orbit", "tv"):
                    # these look straight at a kart: the one nearest the look-at target
                    target = cams[t, KARTS, 3:6]
                    j = int(np.argmin(np.linalg.norm(kart[t, :, :3] - target, axis=1)))
                    c["free_follow"] += 1
                    c["free_follow_centred"] += bool(zz[j] > 0 and np.hypot(xy[j, 0] - 128, xy[j, 1] - 96) < 40)
    noclip = Path(path).with_name(Path(path).name.replace("race_", "noclip_"))
    if noclip.exists():
        with h5py.File(noclip, "r") as h:
            same = len(h["frames"]) == T and int(h.attrs["seed"]) == int(noclip.stem.split("_")[1])
            c["noclip"] += 1
            c["noclip_match"] += bool(same and str(h.attrs["track"]) == track_name)
            m["noclip_replay_max_position_difference"] = float(np.max(h.attrs["replay_max_position_difference"]))
            flat = h["frames"][5 :: max(1, T // 40)]
            c["noclip_frames"] += flat.shape[0] * flat.shape[1]
            c["noclip_blank"] += int((flat.reshape(*flat.shape[:2], -1).std(axis=-1) < 6).sum())
    return c, m


def _savestate(path):
    with h5py.File(path, "r") as h:
        return str(h.attrs["savestate"])


def resim(path, rom, state):
    """Run the race again from its savestate with only its keys and item picks; compare."""
    from recorder.emu import Emu
    from recorder.record import FRAMES_PER_STEP, ITEM_STATUS_PTR, ITEM_STATUS_SIZE, force_item
    from recorder.state import StateReader

    with h5py.File(path, "r") as h:
        keys, kart, forced = h["keys"][:], h["kart"][:], h["item_forced"][:]
    e = Emu(rom)
    e.load(state)
    e.step()
    reader = StateReader(e)
    worst = 0.0
    for t in range(len(kart)):
        s = reader.read()["kart"]
        worst = max(worst, float(np.abs(s - kart[t]).max()))
        if t == len(kart) - 1:
            break
        picks = [(k, int(forced[t, k])) for k in np.where(forced[t] >= 0)[0]]
        if picks:
            items = e.emu.memory.unsigned.read_long(ITEM_STATUS_PTR)
            for k, config in picks:
                force_item(e, items + k * ITEM_STATUS_SIZE, config)
        e.drive({k: int(keys[t, k]) for k in range(KARTS)})
        for i in range(FRAMES_PER_STEP):
            e.emu.skip_next_frame()
            e.step()
    e.close()
    return worst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--resim", type=int, default=0, help="races to run again from their keys")
    p.add_argument("--rom", type=Path, default=Path("roms/mkds.nds"))
    p.add_argument("--state", type=Path, help="--resim: the savestate (default: each race file's own)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", type=Path, help="also write the report here (the emulators print to stdout)")
    args = p.parse_args()
    files = sorted(args.folder.glob("race_*.h5"))
    total, metrics = Counter(), {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for c, m in pool.imap_unordered(audit_file, files):
            total.update(c)
            for k, v in m.items():
                metrics[k] = max(metrics.get(k, v), v)
        worst = None
        if args.resim:
            jobs = [(str(f), args.rom, args.state or _savestate(f)) for f in files[: args.resim]]
            pool2 = mp.get_context("spawn").Pool(len(jobs), maxtasksperchild=1)
            worst = pool2.starmap(resim, jobs)
            pool2.close()
    ratio = lambda a, b: total[a] / total[b] if total[b] else None
    results = {
        "drift_after_r_press": ratio("r_press_drift", "r_press"),
        "drift_without_r_press": ratio("drift_start_no_press", "drift_start"),
        "drift_without_r_held": ratio("drift_steps_released", "drift_steps"),
        "steer_follows_keys": ratio("steer_side", "steer"),
        "a_speeds_up": ratio("a_faster", "a_slow"),
        "b_slows": ratio("b_slower", "b_fast"),
        "item_lost_without_l": ratio("item_lost_no_l", "item_lost"),
        "state_finite": ratio("state_finite", "state_values"),
        "positions_on_course": ratio("on_course", "kart_steps"),
        "placings_valid": ratio("place_ok", "steps"),
        "leaderboard_valid": ratio("board_ok", "steps"),
        "scale_valid": ratio("scale_ok", "scale_values"),
        "finished_count_monotonic": ratio("monotonic", "races"),
        "race_ends_properly": ratio("ends_properly", "races"),
        "own_kart_in_own_view": ratio("own_ok", "own"),
        "replay_max_position_difference": metrics.get("replay_max_position_difference"),
        "blank_frames": ratio("blank", "frames"),
        "hud_detected_in_kart_views": ratio("kart_hud", "kart_frames"),
        "free_camera_hud_frames": ratio("free_hud", "free_frames"),
        "hud_in_frames_marked_hidden": ratio("hidden_hud", "hidden_frames"),
        "free_camera_max_step": metrics.get("free_camera_max_step"),
        "free_camera_kart_in_view": ratio("free_kart_in_view", "free_steps"),
        "free_camera_followed_kart_centred": ratio("free_follow_centred", "free_follow"),
        "resim_identical": None if worst is None else float(all(w == 0.0 for w in worst)),
        "noclip_steps_match": ratio("noclip_match", "noclip"),
        "noclip_replay_max_position_difference": metrics.get("noclip_replay_max_position_difference"),
        "noclip_blank_frames": ratio("noclip_blank", "noclip_frames"),
        "pickup_at_present_box": ratio("pickup_at_box", "pickups"),
        "resim_identical_to_source": (
            None if "resim_difference_to_source" not in metrics else float(metrics["resim_difference_to_source"] == 0.0)
        ),
    }
    failed = []
    for name, value in results.items():
        if value is None:
            continue
        op, limit = CHECKS[name]
        if not (value >= limit if op == ">=" else value <= limit):
            failed.append(name)
    report = dict(
        races=total["races"],
        counts={k: total[k] for k in sorted(total)},
        results={k: (round(v, 4) if v is not None else None) for k, v in results.items()},
        thresholds={k: f"{op} {v}" for k, (op, v) in CHECKS.items()},
        resim_worst_difference=worst,
        failed=failed,
        info=dict(
            replay_lag_frames_max=metrics.get("replay_lag_frames_max"),
            resim_difference_to_source=metrics.get("resim_difference_to_source"),
        ),
    )
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
