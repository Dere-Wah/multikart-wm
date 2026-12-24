"""What the transition model sees of one course's state: the state spec of a cache.

    spec = Spec.from_meta(json.loads((cache / "meta.json").read_text()))
    spec.continuous, spec.categorical, spec.c_box, spec.map_extent

A cache built from races recorded with each kart's up direction, its state words and the course's objects
(transition.data build) gets its course's own spec, found from its recordings (transition.state.course):

    kart columns    up_x, up_y, up_z (continuous: the kart's tilt on slopes, walls and loops), and one yes/no column
                    per bit of the game's kart state words that changes on this course (in the air, in a cannon, ...),
                    named "flags:5", "state44:4" and so on
    floor classes   the floor types this course has
    object rows     after the item boxes, one row of the box array per course map object, with the box columns
                    (present, respawn, x, y, z) and the course's object columns (velocity, rotation, state counter
                    and state, and the record words that change)
    box_jump        per continuous box column, the change beyond which a row has jumped (a box back at the top of its
                    lane, a pinball back at its start, a state counter reset) and its next value is predicted outright
                    instead of as a change
    map_extent      the course's x, z extent, for the learned map

A cache with no spec in its meta.json gets the default: the fields of transition.state.fields over Yoshi Falls'
extent, without course objects.
"""

from dataclasses import dataclass

from transition.state.fields import CATEGORICAL, CONTINUOUS, KARTS, TIMERS

DEFAULT_MAP_EXTENT = (-2900.0, -2000.0, 4800.0, 3600.0)  # Yoshi Falls: x0, z0, width, height


@dataclass(frozen=True)
class Spec:
    continuous: tuple = CONTINUOUS
    categorical: tuple = tuple(CATEGORICAL.items())  # (name, classes) pairs, in order
    box_continuous: int = 4  # continuous columns of a box row after "present" (respawn, x, y, z, ...)
    object_rows: int = 0  # rows at the end of the box array that are course objects, never taken
    box_jump: tuple | None = None  # per continuous box column; None: a position move over data.BOX_JUMP
    map_extent: tuple = DEFAULT_MAP_EXTENT

    @classmethod
    def from_meta(cls, meta):
        s = meta.get("spec")
        if s is None:
            return cls()
        return cls(
            continuous=tuple(s["continuous"]),
            categorical=tuple((n, tuple(c)) for n, c in s["categorical"]),
            box_continuous=int(s["box_continuous"]),
            object_rows=int(s["object_rows"]),
            box_jump=None if s.get("box_jump") is None else tuple(s["box_jump"]),
            map_extent=tuple(s["map_extent"]),
        )

    def to_meta(self):
        return dict(
            continuous=list(self.continuous),
            categorical=[[n, list(c)] for n, c in self.categorical],
            box_continuous=self.box_continuous,
            object_rows=self.object_rows,
            box_jump=None if self.box_jump is None else list(self.box_jump),
            map_extent=list(self.map_extent),
        )

    @property
    def default(self):
        return self == Spec()

    @property
    def c_kart(self):
        return len(self.continuous)

    @property
    def cat_sizes(self):
        return [len(c) for _, c in self.categorical]

    @property
    def kart_vars(self):
        """The kart's discrete variables: each category, the lap step, each timer's running flag."""
        return [*self.cat_sizes, 2, *[2] * len(TIMERS)]

    @property
    def typed_kart_step_features(self):
        """A kart's features in one step: its continuous fields, lap count, each class one-hot, the bump flags (zeros:
        bumps enter as pairs) and each timer's exact on/off."""
        return self.c_kart + 1 + sum(self.cat_sizes) + KARTS + len(TIMERS)

    @property
    def c_box(self):
        return self.box_continuous

    @property
    def box_columns(self):
        """Columns of the box array that are continuous (after "present")."""
        return list(range(1, 1 + self.box_continuous))

    @property
    def box_step_features(self):
        return 1 + self.box_continuous
