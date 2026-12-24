"""How the transition model sees each field of the race state.

A race file's kart state has 39 columns (recorder.fields.KART_FIELDS). The model treats them in three ways:
    continuous    predicted as a change from the last step, by flow matching
    categorical   predicted as a class, drawn from the model's probabilities
    derived       computed from the predicted state (place, race time, race progress), never predicted
qx and qz are always 0: the game keeps a kart's heading in its rotation (qy, qw) and its tilt on slopes, walls and
loops in its up direction, which a course's own spec adds (transition.state.spec). These lists are the default spec.
"""

KARTS = 8
ITEMS = 75

CONTINUOUS = (
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "qy",
    "qw",
    "speed",
    "scale_x",
    "scale_y",
    "scale_z",
    "lap_progress",
    "race_progress",
    "boost",
    "mushroom",
    "star",
    "shrink",
    "ink",
    "boo",
    "bullet",
)
POSITION = (0, 1, 2)  # indices of x, y, z in CONTINUOUS
# Timers: exactly 0 until something starts them. boost, mushroom and shrink count down to 0; star, ink, boo and
# bullet count up to a cap and hold it until the kart respawns. Each gets its exact on/off state as an input (history
# noise of about 4 would blur 0 against a start value of 3) and a yes/no "running next step"; when it says no, the
# timer is 0.
TIMERS = ("boost", "mushroom", "star", "shrink", "ink", "boo", "bullet")
TAKE_RADIUS = 60.0  # game units: recorded box pickups happen within about 43 units of the box

# name: the values it takes (index = class). Values outside the list map to the nearest class.
CATEGORICAL = {
    "drift": (-1, 0, 1),
    "drift_swings": (0, 1, 2, 3, 4),
    "item": tuple(range(20)),
    "item_count": (0, 1, 2, 3),
    "roulette": (0, 1, 2),
    "dragged": tuple(range(20)),
    "dragged_count": (0, 1, 2, 3),
    "falling": (0, 1),
    "rescue": (0, 1),
    "hit": (0, 1, 2, 3, 4, 5, 6),
    "floor": (0, 7, 17),
    "finished": (0, 1),
}
LAP_STEP = (0, 1)  # the lap count's change in one step, predicted as a class
KEY_BITS = ("A", "B", "LEFT", "RIGHT", "R", "L")  # the keys a player holds
ITEM_TYPES = (
    "ITEM_BANANA",
    "ITEM_BOMB",
    "ITEM_F_BOX",
    "ITEM_GESSO",
    "ITEM_KILLER",
    "ITEM_KINOKO",
    "ITEM_KINOKO_P",
    "ITEM_KOURA_G",
    "ITEM_KOURA_R",
    "ITEM_KOURA_W",
    "ITEM_STAR",
    "ITEM_TERESA",
    "ITEM_THUNDER",
)
CHARACTERS = (
    "CHAR_MARIO",
    "CHAR_DK",
    "CHAR_KINOPIO",
    "CHAR_KOOPA",
    "CHAR_PEACH",
    "CHAR_WARIO",
    "CHAR_YOSHI",
    "CHAR_LUIGI",
    "CHAR_KARON",
    "CHAR_DAISY",
    "CHAR_WALUIGI",
    "CHAR_ROBO",
    "CHAR_HEYHO",
)
KART_MODELS = 64  # kart model ids are below this

ITEM_STEP_FEATURES = 7  # active, x, y, z, vx, vy, vz
# Item boxes (recorder.fields.ITEM_BOX_FIELDS: present, respawn, x, y, z): presence is a class, the rest continuous
# changes.
BOX_POSITION = (1, 2, 3)  # x, y, z among a box row's continuous columns (after "present")
