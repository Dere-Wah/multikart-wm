"""How long a course's texture animations last (moving lights, water, clouds), read from the ROM.

The course archive (data/Course/<course>.carc) holds them for its model and for its sky (course_model, course_model_V):
textures that move (NSBTA) and textures that are swapped (NSBTP). They run on the race clock, one frame of the animation
a frame of the race, and start again at the end, so clock % length says what they show.
"""

import struct

import ndspy.lz10
import ndspy.narc
import ndspy.rom

from recorder.bot.track import TRACKS

FILES = tuple(f"course_model{sky}.{kind}" for sky in ("", "_V") for kind in ("nsbta", "nsbtp"))


def _u16(data, at):
    return struct.unpack_from("<H", data, at)[0]


def _lengths(data):
    """The frames of each animation in a Nitro animation file."""
    block = struct.unpack_from("<I", data, 16)[0]  # the file's one block: a name list, then an offset per animation
    count, names = data[block + 9], block + 8
    entries = names + _u16(data, names + 6)
    size = _u16(data, entries)
    offsets = [struct.unpack_from("<I", data, entries + 4 + i * size)[0] for i in range(count)]
    return [_u16(data, block + o + 4) for o in offsets]  # after the animation's 4-byte kind


def lengths(rom_path, track):
    """The different lengths of a course's animations, in race frames."""
    rom = ndspy.rom.NintendoDSRom.fromFile(str(rom_path))
    data = rom.getFileByName(f"data/Course/{TRACKS[track]['course']}.carc")
    narc = ndspy.narc.NARC(ndspy.lz10.decompress(data) if data[0] == 0x10 else data)
    there = [f for f in FILES if f in narc.filenames]
    return sorted({n for f in there for n in _lengths(narc.getFileByName(f)) if n > 1})
