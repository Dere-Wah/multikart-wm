"""The race state's fields, with no emulator dependency: one record per kart, race-level fields,
live items, item boxes and the course's map objects, as recorder.state.StateReader reads them and race
files store them.

Units: positions in game units (y up), velocities in game units per frame, timers in frames.
"""

# fmt: off
KART_FIELDS = (
    "x", "y", "z", "vx", "vy", "vz", "qx", "qy", "qz", "qw", "speed",
    "scale_x", "scale_y", "scale_z",  # kart size: 0.5 when shrunk by lightning (shrinking over ~1 s)
    "lap",            # 0 before the first crossing, 1-3 racing, 4 at the finish, and up from there
                      # for a kart that keeps driving after it
    "lap_progress",   # 0-1 along the current lap
    "race_progress",  # 1.0 at the finish line
    "place",          # 1-8; after the finish, the finishing order
    "finished",       # race status: 0 racing, 1 crossed the finish line, 3 the game ended its race
                      # before it crossed (only without Emu.every_kart_finishes)
    "time_ms",        # race time at the last line crossing, the final time once finished
    "boost",          # drift or boost-panel boost timer
    "mushroom", "star", "shrink", "ink", "boo", "bullet",  # item effect timers
    "drift",          # -1 left, 0 none, +1 right: from the hop that starts a drift until R is released
    "drift_swings",   # pad swings against the turn in this drift (the mini-turbo charge)
    "item", "item_count", "roulette",  # held item config id (addresses.ITEM_CONFIGS), count, roulette state
    "dragged", "dragged_count",        # item trailing the kart, config id and count
    "falling",        # fell off the track
    "rescue",         # carried back by Lakitu
    "hit",            # collision reaction (spin out, flips, ...), 0 none
    "bumped",         # bit mask of the karts it touched this frame
    "floor",          # surface under the kart (DriverCollisionType: road, off-road, boost, ...)
)
# fmt: on
# phase: 0 countdown, 1 racing. The race is over when finished_count reaches 8; the results
# screen follows, and race memory is freed once it is left.
RACE_FIELDS = ("frame", "phase", "finished_count")
# Live items: one fixed row per item instance the game allocates for the race (75 in a VS
# race), so an item keeps its row from the moment it is thrown or dropped until it is gone.
# StateReader.item_types gives each row's MKDSItem type.
ITEM_FIELDS = ("active", "x", "y", "z", "vx", "vy", "vz")
# Item boxes: one row per box on the course, in course order (fixed ones and floating ones, which
# move): there to take; frames since taken, up to 128 (= there); position.
ITEM_BOX_FIELDS = ("present", "respawn", "x", "y", "z")
# More of each kart, kept apart from KART_FIELDS so race files and caches made before keep their
# layout. KART_EXTRA_FIELDS: its up direction (the kart's rotation is a heading, qy/qw; on a slope,
# a loop or a wall the kart tilts to this normal). KART_FLAG_FIELDS (32-bit integers): the game's
# own state bits for it (driver flags, flags2 and field44), which say what it is doing, in the air,
# shot from a cannon, falling and so on; which bits change depends on the course.
KART_EXTRA_FIELDS = ("up_x", "up_y", "up_z")
KART_FLAG_FIELDS = ("flags", "flags2", "state44")
IN_CANNON = ("state44", 14)  # the bit set while a cannon carries the kart, whatever its keys
# Map objects (recorder.addresses.MOBJ_STATE_PTR): one row per instance, fixed for the race, every
# instance but the item boxes (ITEM_BOX_FIELDS has those), stored whole as 32-bit words, its object
# id and record size beside it. What moves differs per course and per object type: a pinball rolls
# (position, velocity), a flipper turns (rotY), a bumper squashes (fields of its own type), so the
# cache takes the words that change (transition.objects).
OBJECT_BASE = dict(  # word offsets of mobj_inst_t fields read as fixed point (/ 4096) or integers
    x=0x04,
    y=0x08,
    z=0x0C,
    vx=0x10,
    vy=0x14,
    vz=0x18,
)
OBJECT_ROT_Y = 0x7E  # u16 angle, 0x10000 a full turn
OBJECT_STATE, OBJECT_COUNTER = 0x8E, 0x84  # state machine: current state (u16), frames in it (u32)
