"""RAM and code addresses in Mario Kart DS (USA, AMCE, revision 0), found by reading the ARM9
code in DeSmuME. Struct layouts come from py-desmume-mkds."""

import ctypes

from desmume.mkds import mkds

MAIN = 0x02000000
MAIN_SIZE = 4 << 20

# Drivers: 8 driver_t structs in a row, starting at the player's (player pointer at
# mkds.RACER_PTR_ADDR, 0x0217ACF8, minus the player's id times the struct size).
DRIVER = ctypes.sizeof(mkds.struct_driver_t)  # 0x5A8

# In the race's per-frame update (0x02062464), the chase camera gets its kart from
# driver_getById(raceConfig->playerDriverId): ldrsb r0, [rconf, #0x62] at 0x020625C0, then
# bl driver_getById at 0x020625C4, then camera_updateChase(camera, driver) at 0x020625D4.
# Replacing r0 before 0x020625C4 makes only the camera follow another kart; everything else
# still reads the real playerDriverId.
CHASE_CAMERA_DRIVER_ID = 0x020625C4

# The race camera's apply step (r0 = camera, kept in r4): it reads position (+0x24) and target
# (+0x18), adds the target height offset (+0x158) to the target and, while shaking (byte +0x130),
# shake offsets; it then sets the up and right vectors, the 1/16-scale look-at fields with the
# elevation (+0x178) added to the eye's height, and the view matrix the 3D engine and culling use.
# CAMERA_APPLIED is right after the matrix is built.
CAMERA_APPLY = 0x02076CD0
CAMERA_APPLIED = 0x02076EC4
CAMERA_POSITION, CAMERA_TARGET, CAMERA_SHAKING = 0x24, 0x18, 0x130
CAMERA_TARGET_OFFSET_Y, CAMERA_ELEVATION = 0x158, 0x178
# Sets a screen's master brightness (r0 = its register, r1 = level: 0 normal, below 0 toward
# black, above toward white), and only writes that register. The game fades the top screen to
# black and back (about 2 s) while Lakitu brings the player's kart (driver 0) back after a fall,
# which would black out every view, the free camera's included.
SET_MASTER_BRIGHTNESS = 0x02148908
TOP_MASTER_BRIGHTNESS = 0x0400006C

# The top screen's 3D view is the main engine's layer 0; the HUD (placing, lap, item box) is all
# on its sprite layer. Kart name tags are 3D.
HUD_LAYER = 4

# hudDriverId() (0x020B4D9C) returns raceConfig->playerDriverId (cpuDriverId in demo races); this is
# its bx lr. All its callers are HUD and interface code (0x020AE910-0x020C9F14): returning another
# id draws that kart's placing, item, lap and finished layout. Some callers only run once a kart
# has finished. The "GOAL!" banner does not go through it: it shows in the player's view alone,
# when the player's kart finishes.
HUD_DRIVER_ID_RETURN = 0x020B4DBC

# When a kart crosses the finish line, the finish handler (0x0203DE88) marks it finished, then
# asks 0x0203EF58 whether the race is over; in a VS race that is true once the player's kart
# finishes, and the handler then ends the race for everyone else (0x0203EE28: estimated times,
# status 3). This is the check of that answer; returning 0 there lets every kart finish.
RACE_OVER_CHECK = 0x0203DE98
# raceStatus->uncontrollable (+0x4F0) is set every frame once the player's kart has finished; the
# camera then switches every view to the player's finish sequence (circling the player's kart).
# This is its getter's bx lr (0x0203C5E4), which every reader goes through.
PLAYER_FINISHED_RETURN = 0x0203C5F0

# Name tags: a pointer to the tag table, which holds one tag pointer per driver id (null for
# the player, who has no tag). The tag loop skips null entries.
NAME_TAGS_PTR = 0x0217AEB0

# Input units: one per driver.inputId, 0x5C bytes each in this ROM (py-desmume-mkds's
# input_unit_t is 0x60). Every kart's control update reads its held keys from here, CPU karts
# included: their AI fills A, L, X and R, and steers by rotating the kart directly.
INPUT_HELD_KEYS = 0x0217560A
INPUT_UNIT = 0x5C
# The keys pressed this frame (held now, not held the frame before), just before the held keys.
# The control update takes a hop (and so a drift) from a press of R here, not from held R.
INPUT_PRESSED_KEYS = INPUT_HELD_KEYS - 2

# Driver field7C bit 0x02 marks a kart the AI drives. With it clear, the kart steers from the
# d-pad bits of its input unit like the player's kart.
AI_DRIVEN = 0x02

# The race status (*RACE_STATUS_PTR_ADDR) starts with the race's tick counter: one tick per logic
# update. A frame the game runs late has no tick (a lag frame), and whether that happens depends on
# what the camera shows, so replays with another view are keyed to ticks, not to emulated frames.
RACE_TICK = 0x0

# Item boxes are map objects (mobj_inst_t) of course object id 0x0065 (fixed) or 0x00C9 (floating:
# on Yoshi Falls these drift along the water, so their position changes). A record's course entry
# pointer (+0x9C) points at its NKM OBJI entry, whose object id is at +0x24. Flags (+0x02) bit 0 is
# set while the box is taken; the word at +0xA4 counts frames since it was taken and stays at 128
# while it is there (it is back about 2 s after a pickup). The rest of the record (spin, bounce,
# fade and visibility with distance to the camera) is display only.
ITEM_BOX_OBJECT_IDS = (0x65, 0xC9)
MOBJ_OBJI_ENTRY, OBJI_OBJECT_ID = 0x9C, 0x24
ITEM_BOX_FLAGS, ITEM_BOX_TAKEN = 0x02, 0x1
ITEM_BOX_TIMER, ITEM_BOX_TIMER_FULL = 0xA4, 128
# The course's map objects (mobj_state_t, pointed to from here): a list of instance pointers and
# its count, fixed for the race. Every instance starts with mobj_inst_t (MOBJ_BASE_SIZE bytes:
# object id, flags, position, velocity, scale, matrix, ..., rotY, its state machine); the fields
# of its own type follow. Instances of a type sit next to each other, so a record's size is the
# distance to the next instance, at most MOBJ_RECORD_MAX.
MOBJ_STATE_PTR = 0x0217B4D0
MOBJ_BASE_SIZE, MOBJ_RECORD_MAX = 0xA0, 0x300

# Start of a kart's control update, with the driver in r5 and before any read of its keys.
# It runs once the countdown is over.
CONTROL_UPDATE = 0x01FFC710

# Driver flags (driver_t.flags): Lakitu carries the kart back. A kart that fell off the
# track has preRespawnCounter > 0 until then, and leftRightDir is the drift direction
# (-1, 0, +1) while it drifts.
FLAG_RESCUE = 0x2000000
# Driver field7C bit set when the kart crosses the finish line; the AI then drives it.
FINISHED_AI = 0x1000

# Item status: a pointer in DTCM (read through the bus, not MAIN) to one 0x210-byte
# it_driver_item_status_t per driver id. Offsets: roulette state (0 none, 1 rolling,
# 2 stopping), held item config id and count (itemSlot), dragged item config id and count.
ITEM_STATUS_PTR = 0x027E00C8
ITEM_STATUS_SIZE = 0x210
ITEM_ROULETTE, ITEM_HELD, ITEM_HELD_COUNT, ITEM_DRAGGED, ITEM_DRAGGED_COUNT = 0x00, 0x30, 0x38, 0x5C, 0x78
# Item config ids, as the item box hands them out. "seen" ones were matched to the HUD's item
# icon; the others follow the game's item order and are not yet seen in a race.
ITEM_NONE = 19
ITEM_CONFIGS = {
    0: "green shell",
    1: "red shell",
    2: "banana",
    3: "fake item box",
    4: "mushroom",
    5: "triple mushroom",
    6: "bob-omb",
    7: "blue shell",
    8: "lightning",
    9: "triple green shell",
    10: "triple banana",
    11: "triple red shell",
    12: "star",
    13: "golden mushroom",
    14: "bullet bill",
    15: "blooper",
    16: "boo",
    ITEM_NONE: "none",
}
ITEM_CONFIGS_SEEN = {0, 1, 2, 3, 4, 5, 7, 10, 15, ITEM_NONE}

# Live items (shells, bananas, bombs, ... on the track or trailing a kart): a heap table of
# 14 it_itemset_t of 0x44 bytes, one per MKDSItem type, found by its pattern at race start.
# Each points to a list of instance pointers, active ones first; instances are 0x170 bytes in
# this ROM (py-desmume-mkds's it_item_inst_t is 0x12C, but its leading fields match).
ITEM_SET_SIZE = 0x44
ITEM_SET_INSTANCES, ITEM_SET_TOTAL, ITEM_SET_ACTIVE = 0x04, 0x08, 0x10
ITEM_TYPES = 14

# The game's key bits (the DS KEYINPUT order, active high).
GAME_BITS = {
    "A": 0x1,
    "B": 0x2,
    "SELECT": 0x4,
    "START": 0x8,
    "RIGHT": 0x10,
    "LEFT": 0x20,
    "UP": 0x40,
    "DOWN": 0x80,
    "R": 0x100,
    "L": 0x200,
    "X": 0x400,
    "Y": 0x800,
}
