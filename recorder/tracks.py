"""The 32 race courses of Mario Kart DS: their names here, course files, game ids and cup places.

    from recorder.tracks import TRACKS, course_info
    TRACKS["waluigi_pinball"].course      # "pinball_course": data/Course/pinball_course.carc
    course_info("roms/mkds.nds", "gcn_baby_park")["laps"]   # 5

A course is reached in a VS race by its game id (recorder.menu holds it in place while the race loads),
so locked cups need no unlocking. Cups are listed in the cup screen's order: the four Nitro cups,
then the four Retro cups, each with its four courses top to bottom.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Track:
    name: str  # how this repository names the course (savestates, race folders, caches)
    course: str  # the course file's name in data/Course/ and in the game's CourseId enum
    cup: int  # 0-3 Nitro (Mushroom, Flower, Star, Special), 4-7 Retro (Shell, Banana, Leaf, Lightning)
    slot: int  # 0-3, the course's place in its cup
    title: str

    @property
    def course_id(self):
        """The game's CourseId for this course (needs py-desmume-mkds; the rest of this module does not)."""
        from desmume.mkds import mkds

        return getattr(mkds, f"COURSE_{self.course.upper()}")


_CUPS = (
    (("figure_8_circuit", "cross_course", "Figure-8 Circuit"),
     ("yoshi_falls", "bank_course", "Yoshi Falls"),
     ("cheep_cheep_beach", "beach_course", "Cheep Cheep Beach"),
     ("luigis_mansion", "mansion_course", "Luigi's Mansion")),
    (("desert_hills", "desert_course", "Desert Hills"),
     ("delfino_square", "town_course", "Delfino Square"),
     ("waluigi_pinball", "pinball_course", "Waluigi Pinball"),
     ("shroom_ridge", "ridge_course", "Shroom Ridge")),
    (("dk_pass", "snow_course", "DK Pass"),
     ("tick_tock_clock", "clock_course", "Tick-Tock Clock"),
     ("mario_circuit", "mario_course", "Mario Circuit"),
     ("airship_fortress", "airship_course", "Airship Fortress")),
    (("wario_stadium", "stadium_course", "Wario Stadium"),
     ("peach_gardens", "garden_course", "Peach Gardens"),
     ("bowser_castle", "koopa_course", "Bowser Castle"),
     ("rainbow_road", "rainbow_course", "Rainbow Road")),
    (("snes_mario_circuit_1", "old_mario_sfc", "SNES Mario Circuit 1"),
     ("moo_moo_farm", "old_momo_64", "N64 Moo Moo Farm"),
     ("gba_peach_circuit", "old_peach_agb", "GBA Peach Circuit"),
     ("gcn_luigi_circuit", "old_luigi_gc", "GCN Luigi Circuit")),
    (("snes_donut_plains_1", "old_donut_sfc", "SNES Donut Plains 1"),
     ("n64_frappe_snowland", "old_frappe_64", "N64 Frappe Snowland"),
     ("gba_bowser_castle_2", "old_koopa_agb", "GBA Bowser Castle 2"),
     ("gcn_baby_park", "old_baby_gc", "GCN Baby Park")),
    (("snes_koopa_beach_2", "old_noko_sfc", "SNES Koopa Beach 2"),
     ("n64_choco_mountain", "old_choco_64", "N64 Choco Mountain"),
     ("gba_luigi_circuit", "old_luigi_agb", "GBA Luigi Circuit"),
     ("gcn_mushroom_bridge", "old_kinoko_gc", "GCN Mushroom Bridge")),
    (("snes_choco_island_2", "old_choco_sfc", "SNES Choco Island 2"),
     ("n64_banshee_boardwalk", "old_hyudoro_64", "N64 Banshee Boardwalk"),
     ("gba_sky_garden", "old_sky_agb", "GBA Sky Garden"),
     ("gcn_yoshi_circuit", "old_yoshi_gc", "GCN Yoshi Circuit")),
)  # fmt: skip

TRACKS = {
    name: Track(name, course, cup, slot, title)
    for cup, courses in enumerate(_CUPS)
    for slot, (name, course, title) in enumerate(courses)
}


def by_course_id(course_id):
    """The Track whose game CourseId is `course_id`."""
    return next(t for t in TRACKS.values() if t.course_id == course_id)


def track(name):
    """The Track called `name`; a KeyError lists the names."""
    if name not in TRACKS:
        raise KeyError(f"unknown track {name!r}; tracks: {', '.join(TRACKS)}")
    return TRACKS[name]


def course_info(rom_path, name):
    """What the course file says about the race: its lap count (the STAG section)."""
    from recorder.bot.track import _sections, read_nkm

    # STAG has no entry count: the word where other sections keep it holds its own course number
    # (not the game's CourseId) and nrLaps.
    _, word, _ = _sections(read_nkm(rom_path, name))["STAG"]
    return dict(laps=word >> 16)
