"""Go through the Mario Kart DS menus with timed presses, saving both screens after each press.

    uv run python -m recorder.menu --vs --track yoshi_falls --save roms/yoshi_falls_vs.dst   # a VS race savestate
    uv run python -m recorder.menu --state roms/x.dst --steps "A:6:150 DOWN:6:60" --sheet out/menu.png

--vs boots the ROM and picks Single Player -> VS -> Mario -> B Dasher -> 150cc -> a course -> OK,
then saves during the countdown, with 7 CPU karts. The course (--track, recorder.tracks) is reached by
its game id: the menus pick Yoshi Falls, and the course id is held at the track's own from the
confirm until the race has loaded, so any course loads, its cup locked or not. A step is
BUTTONS:HELD:WAIT (frames), with buttons joined by "+", "-" for none, or touch,X,Y to tap the
bottom screen. DeSmuME keeps the game's save memory in $XDG_CONFIG_HOME/desmume/mkds.dsv;
without it the game first asks about the nickname and emblem, which --vs answers.
"""

import argparse
import os
from pathlib import Path

from desmume.mkds import mkds
from PIL import Image, ImageDraw

from recorder.emu import Emu
from recorder.tracks import track

BOOT_FRAMES = 600
FIRST_BOOT = "A:6:150 A:6:150 A:6:150 A:6:150"  # nickname OK, show it in races, no emblem -> main menu
VS_RACE = (
    "A:6:150 DOWN:6:60 DOWN:6:60 A:6:150 "  # Single Player -> VS
    "A:6:180 A:6:180 "  # Mario, B Dasher
    "RIGHT:6:60 RIGHT:6:60 "  # class 50cc -> 150cc (CPU normal, free rules, no teams)
    "touch,128,172:6:180 "  # OK
    "A:6:180 DOWN:6:90 A:6:240"  # Mushroom Cup -> Yoshi Falls
)
CONFIRM_FRAMES = 306  # the confirm (A held 6 frames), the course loading and the countdown's start


def save_file():
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "desmume" / "mkds.dsv"


def run(e, step):
    keys, held, wait = step.split(":")
    touch = keys.startswith("touch")
    if touch:
        _, x, y = keys.split(",")
        e.emu.input.touch_set_pos(int(x), int(y))
    for _ in range(int(held)):
        e.step(() if touch or keys == "-" else keys.split("+"))
    if touch:
        e.emu.input.touch_release()
    for _ in range(int(wait)):
        e.step()


def confirm_course(e, course_id):
    """Confirm the course on screen, with the game's course id held at `course_id` until it loads."""
    for f in range(CONFIRM_FRAMES):
        e.emu.memory.write_long(mkds.COURSE_ID_ADDR, (e.u32(mkds.COURSE_ID_ADDR) & ~0xFF) | course_id)
        e.step(("A",) if f < 6 else ())
    loaded = e.u32(mkds.COURSE_ID_ADDR) & 0xFF
    if loaded != course_id:
        raise RuntimeError(f"course {loaded} loaded, not {course_id}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rom", type=Path, default=Path("roms/mkds.nds"))
    p.add_argument("--state", type=Path, help="start from this savestate instead of booting")
    p.add_argument("--vs", action="store_true", help="the steps to a VS race (implies booting)")
    p.add_argument("--track", default="yoshi_falls", help="--vs: the course (recorder.tracks)")
    p.add_argument("--steps", default="")
    p.add_argument("--sheet", type=Path, default=Path("out/menu.png"))
    p.add_argument("--save", type=Path, help="savestate to write at the end")
    args = p.parse_args()

    steps = args.steps
    if args.vs:
        steps = VS_RACE if save_file().exists() else f"{FIRST_BOOT} {VS_RACE}"
    e = Emu(args.rom)
    if args.state and not args.vs:
        e.load(args.state)
    else:
        for _ in range(BOOT_FRAMES):
            e.step()
    shots = [("start", e.emu.screenshot())]
    for step in steps.split():
        run(e, step)
        shots.append((step, e.emu.screenshot()))
    if args.vs:
        confirm_course(e, track(args.track).course_id)
        shots.append((args.track, e.emu.screenshot()))
    sheet = Image.new("RGB", (256 * len(shots), 384 + 14), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(shots):
        sheet.paste(im, (256 * i, 14))
        draw.text((256 * i + 2, 1), f"{i}: {label}", fill="black")
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.sheet)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        e.save(args.save)
    e.close()
    print(f"{len(shots) - 1} steps -> {args.sheet}" + (f", {args.save}" if args.save else ""))


if __name__ == "__main__":
    main()
