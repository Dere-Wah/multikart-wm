# Vendored from kart-wm (https://github.com/aliabbaspanju/kart-wm, game_wms/recorder/driver.py),
# MIT License, Copyright (c) 2026 Ali Abbas Panju; see recorder/bot/LICENSE.
"""Scripted driver for Mario Kart DS world-model data, modeled on game_wms.tuxkart.driver.

The driver switches between behavior modes every few seconds, so the data covers
states a clean racing line never visits:
    race       follow the CPU drivers' route, on one of its lanes
    wrong_way  turn around and drive the lap backwards
    wander     weave across the road, sometimes the wrong way
    edge       aim at the road edge: on Yoshi Falls scrape the outer wall, or the inner
               edge above the waterfall pool, where the kart sometimes drops in; on Moo
               Moo Farm scrape the fence on either side
    idle       coast, brake or reverse for a moment
    stop       brake to a standstill and sit there with nothing (or only steering)
               pressed for a few seconds; the base data never picks it, collect.py
               --focus does (FOCUS_MODE_MIX)
Random key bursts and stuck recovery (reverse out) apply on top. There is no rescue
key: when the kart falls off the course, Lakitu puts it back by himself. Where the
road edges and falls are depends on the track (TUNING).

Steering is the D-pad, so the driver computes an analog target and taps left/right
to match it on average (sigma-delta), like a player feathering the pad. Drifting
follows the corners of the route ahead: hop into the corner with its direction held,
keep R through it, for some drifts swing the pad against the turn to charge a
mini-turbo, and let go as the road straightens. Item uses the Time Trial mushrooms.
(Changed here from kart-wm, which drifted only when the kart was already far off
its aim.)
"""

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from recorder.bot.track import ground_angle

# Dataset action layout, one 0/1 entry per key. up = A (accelerate), down = B
# (brake, reverse when stopped), drift = R, item = L.
ACTION_KEYS = ("up", "down", "left", "right", "drift", "item")
UP, DOWN, LEFT, RIGHT, DRIFT, ITEM = range(len(ACTION_KEYS))

MODES = ("race", "wrong_way", "wander", "edge", "idle", "stop")
RACE, WRONG_WAY, WANDER, EDGE, IDLE, STOP = range(len(MODES))
BASE_MODE_MIX = np.array([0.40, 0.20, 0.20, 0.13, 0.07, 0.0])
# The base data has the kart at rest with nothing pressed only 0.2% of the time (coasting
# from top speed takes over 3 s and idle rarely lasts that long), so a model trained on
# it creeps forward when you let go. Fine-tuning data for that: a third stopping.
FOCUS_MODE_MIX = np.array([0.30, 0.12, 0.12, 0.06, 0.05, 0.35])
# collect --focus shortcuts: mostly racing, so the kart is on a shortcut loop when it gets there.
SHORTCUT_MODE_MIX = np.array([0.75, 0.05, 0.10, 0.05, 0.05, 0.0])
MODE_SECONDS = {RACE: (5, 20), WRONG_WAY: (5, 15), WANDER: (3, 12), EDGE: (2, 6), IDLE: (0.5, 2), STOP: (3, 9)}
_MEAN_MODE_SECONDS = np.array([np.mean(MODE_SECONDS[m]) for m in range(len(MODES))])
STOPPED_SPEED = 0.3  # stop mode brakes until the kart is slower than this
# Per track (track.TRACKS):
#   race_lanes    route loops (track.Track.loops) the race mode picks from
#   road_offsets  sideways range wander keeps to, in track.Track half-widths (positive =
#                 right of the direction of the lap)
#   edge_offsets  {side: range} edge mode aims at
#   fallen_y      below this height the kart has fallen off the course
#   drifts        optional share of the drifts a style would do, for narrow roads without rails
#   max_lookahead optional cap on Style.lookahead, for tracks with hairpins a long aim cuts
#                 into a rail
# Offsets were measured by driving the lap at fixed offsets.
TUNING = {
    # Loops 4-7 take the inner lane of the left hairpin (path 4), which drops a kart
    # without a mushroom into the water at the same spot every lap. The course circles
    # the waterfall pool: the inside (+) edge drops into the water past ~0.35, while the
    # outside (-) is a wall that a kart aiming 1.4 out only scrapes along. The road never
    # goes below y ~880; the river and the pool under the falls are ~520.
    "yoshi_falls": dict(
        race_lanes=(0, 1, 2, 3),
        road_offsets=(-0.9, 0.3),
        edge_offsets={-1.0: (0.8, 1.5), 1.0: (0.35, 0.8)},
        fallen_y=750.0,
    ),
    # A dirt road between fences at about +-0.5 (the checkpoint lines reach well past
    # them): aiming 0.9 out scrapes along a fence at a third of top speed, 1.6 out pins
    # the kart against it. Nothing to fall off; all four loops are fine.
    "moo_moo_farm": dict(
        race_lanes=(0, 1, 2, 3),
        road_offsets=(-0.4, 0.4),
        edge_offsets={-1.0: (0.6, 1.2), 1.0: (0.6, 1.2)},
        fallen_y=-np.inf,
    ),
    # Walled all the way round (no falls), with rails much closer than the checkpoint lines
    # suggest: driving at fixed offsets (game_wms.mkds.tune in kart-wm) the kart pins on the left rail
    # at ~-0.55 and the right at ~+0.8, and even 0.1 left of the route jams on the inner
    # rail of the hairpin at lap 0.45. Loops 2-3 take a line that jams at lap 0.37.
    # Aiming 375-500 ahead cuts that hairpin into its inner rail for good; 250 gets round.
    "waluigi_pinball": dict(
        race_lanes=(0, 1),
        road_offsets=(-0.15, 0.15),
        edge_offsets={-1.0: (0.5, 1.0), 1.0: (0.7, 1.3)},
        fallen_y=-np.inf,
        max_lookahead=300.0,
    ),
    # Narrow streets and alleys: edge mode jams against walls beyond ~0.5 half-widths, and
    # lookahead past 300 cuts corners into them (and under ~200 misses the mud alley's gap).
    # Loops 2-3 are track.SHORTCUTS (mud alley, lawn-to-dock jump): they jam the bot often
    # enough that they're collected separately, with collect --focus shortcuts.
    "delfino_square": dict(
        race_lanes=(0, 1),
        road_offsets=(-0.2, 0.2),
        edge_offsets={-1.0: (0.3, 0.5), 1.0: (0.3, 0.5)},
        fallen_y=-np.inf,
        max_lookahead=300.0,
    ),
    # Narrow, without rails, over nothing. Aiming past 190 ahead cuts the climbing spiral (lap 0.2) and drops a kart
    # off its inside; drifts cause half of the other falls. _in_loop drives the loop (lap 0.3).
    "rainbow_road": dict(
        race_lanes=(0,),
        road_offsets=(-0.04, 0.04),
        edge_offsets={-1.0: (0.05, 0.12), 1.0: (0.05, 0.12)},
        fallen_y=-np.inf,
        max_lookahead=150.0,
        drifts=0.3,
    ),
}
# A course not measured yet: every route loop, a narrow band around the route for wander and edge
# modes (narrow roads and rails keep a kart there), and a fall known by Lakitu's teleport back
# (TELEPORT_DISTANCE) rather than by a height. Measure a course and add it to TUNING for wider play.
DEFAULT_TUNING = dict(
    race_lanes=None,
    road_offsets=(-0.1, 0.1),
    edge_offsets={-1.0: (0.15, 0.3), 1.0: (0.15, 0.3)},
    fallen_y=-np.inf,
    max_lookahead=300.0,
)
# Stuck = moved less than STUCK_DISTANCE game units over the last STUCK_FRAMES steps.
# Top speed is about 7.5 units per game frame, 30 per step at 15 steps/s.
STUCK_FRAMES = 20
STUCK_DISTANCE = 60.0
# After a fall Lakitu holds the kart still for a few seconds, which must not count as
# stuck (reversing out of the respawn point drops the kart straight back in).
RESPAWN_STEPS = 60
TELEPORT_DISTANCE = 300.0
# Stuck again this soon after reversing out means the aim point is behind a wall (e.g. a
# hairpin's inner rail); then aim just ahead along the route for a while to get round it.
RESTUCK_STEPS = 60
ESCAPE_STEPS = 45
ESCAPE_LOOKAHEAD = 150.0
# A corner: the route turns more than CORNER_ENTER radians over the next CORNER_AHEAD units
# (about a second at top speed); it is over below CORNER_EXIT. On Yoshi Falls about half the
# lap is corner. A drift lasts DRIFT_MIN_STEPS to DRIFT_MAX_STEPS; a mini-turbo needs about 1.5 s
# of drift with the pad swung against the turn a few times.
CORNER_AHEAD = 450.0
CORNER_ENTER = 0.35
CORNER_EXIT = 0.15
DRIFT_MIN_STEPS = 8
DRIFT_MAX_STEPS = 60
DRIFT_OVERTURN = 0.25  # radians the aim may sit on the outside of the turn before letting go


LOOP_AHEAD = 300.0  # game units before a loop from which the bot only drives on
LOOP_STEPS = 15


def tilted(v, up):
    """v, a direction on flat ground, on a road whose normal is `up`."""
    axis = np.array([up[2], 0.0, -up[0]])  # the ground's normal turns into `up` about this
    s, c = np.linalg.norm(axis), up[1]
    if s < 1e-6:
        return v
    axis = axis / s
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


@dataclass
class Style:
    lookahead: float  # game units ahead along the route to aim at
    steer_gain: float
    throttle: float  # fraction of steps A is held once at speed
    steer_noise: float  # stddev of Ornstein-Uhlenbeck steering noise
    random_prob: float  # per-step chance of starting a random-key burst
    drift_prob: float  # chance of drifting through a corner
    item_prob: float  # per-step chance of using a mushroom
    mode_mix: np.ndarray
    miniturbo_prob: float  # chance a drift swings the pad for a mini-turbo

    @classmethod
    def sample(cls, rng, mode_mix=BASE_MODE_MIX, items=False):
        """items: use the mushrooms often (2-8% of steps instead of 0-1%), so they're
        gone within seconds of the start, for targeted data on using them."""
        return cls(
            lookahead=rng.uniform(250, 500),
            steer_gain=rng.uniform(1.5, 4.0),
            throttle=rng.choice([1.0, rng.uniform(0.6, 1.0)]),
            steer_noise=rng.choice([0.0, rng.uniform(0.02, 0.15)]),
            random_prob=rng.choice([0.0, rng.uniform(0.002, 0.015)]),
            drift_prob=rng.uniform(0.2, 1.0),
            item_prob=rng.uniform(0.02, 0.08) if items else rng.uniform(0.0, 0.01),
            # Dirichlet needs positive weights; modes with zero weight stay at zero.
            mode_mix=np.where(mode_mix > 0, rng.dirichlet(20 * np.maximum(mode_mix, 1e-3)), 0.0),
            miniturbo_prob=rng.uniform(0.0, 1.0),
        )

    @classmethod
    def clean(cls, rng, items=False):
        """A good driver: full throttle, steady steering, no random keys, always racing, drifting
        through most corners with a mini-turbo. On Yoshi Falls it finishes in 75-85 s, the pace
        of the game's own CPU drivers (the varied styles of `sample` take about 125 s)."""
        return cls(
            lookahead=rng.uniform(300, 400),
            steer_gain=rng.uniform(2.5, 3.5),
            throttle=1.0,
            steer_noise=0.0,
            random_prob=0.0,
            drift_prob=rng.uniform(0.6, 1.0),
            item_prob=rng.uniform(0.02, 0.08) if items else rng.uniform(0.0, 0.01),
            mode_mix=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            miniturbo_prob=rng.uniform(0.7, 1.0),
        )

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else float(v) for k, v in asdict(self).items()}


class Driver:
    def __init__(self, track, style, rng, fps, start_mode=None, lanes=None):
        """start_mode: the first mode (default race); STOP sits still where the kart is.
        lanes: the loops race mode picks from (default the track's race_lanes)."""
        self.track = track
        self.tune = TUNING.get(track.name, DEFAULT_TUNING)
        self.style = style
        self.rng = rng
        self.fps = fps
        self.race_lanes = tuple(lanes or self.tune["race_lanes"] or range(len(track.loops)))
        self._pick_lane()
        self.ou = 0.0
        self.steer_acc = 0.0
        self.throttle_acc = 0.0
        self.burst_left = 0
        self.burst_keys = None
        self.drift_left = self.drift_steps = 0
        self.drift_dir = RIGHT
        self.swing = 0  # steps per pad swing during a mini-turbo drift, 0 for none
        self.corner_seen = False  # the drift decision for the current corner is made
        self.history = deque(maxlen=STUCK_FRAMES)
        self.cooldown = 0
        self.reverse_left = 0
        self.last_stuck = -(10**9)
        self.escape_left = 0
        self.lookahead = min(style.lookahead, self.tune.get("max_lookahead", np.inf))
        p = style.mode_mix / _MEAN_MODE_SECONDS
        self.switch_probs = p / p.sum()
        self.mode = RACE
        self.mode_left = self._mode_steps(RACE)
        self.wander_offset = 0.0
        self.wander_flip = False
        self.edge_side = 1.0
        self.edge_offset = 1.0
        self.idle_keys = None
        self.braking = False
        self.stop_steer = 0.0
        self.stopped_steps = self.stop_patience = 0
        if start_mode is not None:
            self._start_mode(start_mode, None)

    def _pick_lane(self):
        self.lane_index = int(self.rng.choice(self.race_lanes))
        self.lane = self.track.loops[self.lane_index]
        self.boosted = False

    def act(self, kart, step):
        keys = self._act(kart, step)
        # A shortcut that needs a mushroom: use one on reaching its boost point (once per pass).
        boost = self.track.boosts.get(self.lane_index) if self.mode == RACE else None
        if boost is not None:
            near = np.hypot(kart["location"][0] - boost[0], kart["location"][2] - boost[1]) < boost[2]
            if near and not self.boosted:
                keys[ITEM] = 1
                self.boosted = True
            elif (
                not near
                and self.boosted
                and np.hypot(kart["location"][0] - boost[0], kart["location"][2] - boost[1]) > 3 * boost[2]
            ):
                self.boosted = False  # left the area: arm it for the next lap
        return keys

    def _act(self, kart, step):
        """kart: location, forward and speed, and on a course with a loop heading (its yaw) and up (its road's
        normal). Returns the held keys as uint8 in ACTION_KEYS order."""
        if self._in_loop(kart):  # nothing but driving on: a kart that stops or turns there drops off
            self.mode, self.mode_left = RACE, max(self.mode_left, LOOP_STEPS)
            self.burst_left = self.drift_left = 0
            self.corner_seen = True
        self.mode_left -= 1
        if self.mode_left <= 0:
            self._start_mode(self.rng.choice(len(MODES), p=self.switch_probs), kart)
        if self.mode == IDLE:
            self.history.clear()
            return self.idle_keys.copy()
        if self.mode == STOP:
            self.history.clear()
            keys = np.zeros(len(ACTION_KEYS), np.uint8)
            if self.braking and kart["speed"] > STOPPED_SPEED:
                keys[DOWN] = 1  # B brakes; held at a standstill it would reverse, so let go then
            else:
                self.braking = False
                if self.rng.random() < self.stop_steer:
                    keys[self.rng.choice([LEFT, RIGHT])] = 1
                self.stopped_steps += 1
                # A mushroom launches the kart; sit still for a second or two first.
                keys[ITEM] = self.stopped_steps > self.stop_patience and self.rng.random() < self.style.item_prob
            return keys

        if self.reverse_left > 0:
            self.reverse_left -= 1
            return self._reverse_keys(kart)
        loc = kart["location"]
        if loc[1] < self.tune["fallen_y"] or (
            self.history and np.linalg.norm(loc - self.history[-1]) > TELEPORT_DISTANCE
        ):
            self.history.clear()
            self.cooldown = RESPAWN_STEPS
        self.history.append(loc)
        self.cooldown = max(self.cooldown - 1, 0)
        full = len(self.history) == self.history.maxlen
        moved = np.linalg.norm(loc - self.history[0]) if full else np.inf
        if moved < STUCK_DISTANCE and step > 15 and self.cooldown == 0:
            if step - self.last_stuck < RESTUCK_STEPS:
                self.escape_left = ESCAPE_STEPS
            self.last_stuck = step
            self.history.clear()
            self.burst_left = self.drift_left = 0
            self.reverse_left = int(self.rng.integers(10, 25))
            self.cooldown = 30
            return self._reverse_keys(kart)

        if self.burst_left > 0:
            self.burst_left -= 1
            return self.burst_keys.copy()
        if self.rng.random() < self.style.random_prob:
            self.burst_left = int(self.rng.integers(4, 15))
            self.burst_keys = self._random_keys()
            return self.burst_keys.copy()

        keys = np.zeros(len(ACTION_KEYS), np.uint8)
        angle = self._heading_error(kart)
        self.ou += -0.15 * self.ou + self.style.steer_noise * self.rng.normal()
        steer = np.clip(self.style.steer_gain * angle + self.ou, -1, 1)
        self.steer_acc = np.clip(self.steer_acc + steer, -1, 1)
        if self.steer_acc >= 0.5:
            keys[RIGHT] = 1
            self.steer_acc -= 1
        elif self.steer_acc <= -0.5:
            keys[LEFT] = 1
            self.steer_acc += 1
        self.throttle_acc += self.style.throttle
        if kart["speed"] < 3.0:
            keys[UP] = 1
            self.throttle_acc = 0.0
        elif self.throttle_acc >= 0.5:
            keys[UP] = 1
            self.throttle_acc -= 1

        # A drift starts with a press of R (a hop) with the corner's direction held, and lasts
        # while R is held. Releasing R after enough swings fires the mini-turbo.
        corner = self._corner(kart)
        if abs(corner) < CORNER_EXIT:
            self.corner_seen = False
        if self.drift_left == 0 and not self.corner_seen and abs(corner) > CORNER_ENTER and kart["speed"] > 4:
            self.corner_seen = True
            if self.rng.random() < self.style.drift_prob * self.tune.get("drifts", 1.0):
                self.drift_left, self.drift_steps = DRIFT_MAX_STEPS, 0
                self.drift_dir = RIGHT if corner > 0 else LEFT
                self.swing = int(self.rng.integers(1, 4)) if self.rng.random() < self.style.miniturbo_prob else 0
        if self.drift_left > 0:
            self.drift_left -= 1
            self.drift_steps += 1
            keys[DRIFT] = keys[UP] = 1
            if self.drift_steps == 1 or (self.swing and self.drift_steps > 2):
                outer = LEFT if self.drift_dir == RIGHT else RIGHT
                swung = self.drift_steps > 2 and (self.drift_steps // self.swing) % 2 == 1
                keys[LEFT] = keys[RIGHT] = 0
                keys[outer if swung else self.drift_dir] = 1
            # Let go when the drift has turned the kart past its aim (on Yoshi Falls the inside of
            # most corners is the waterfall pool), as well as when the corner is over.
            inward = angle if self.drift_dir == RIGHT else -angle
            overturned = inward < -DRIFT_OVERTURN
            if (self.drift_steps >= DRIFT_MIN_STEPS and abs(corner) < CORNER_EXIT) or overturned or kart["speed"] < 3:
                self.drift_left = 0
        keys[ITEM] = self.rng.random() < self.style.item_prob
        return keys

    def _in_loop(self, kart):
        if not self.lane.vertical or "up" not in kart:
            return False
        return kart["up"][1] < 0.7 or self.lane.steep_ahead(self.lane.nearest(kart["location"])[2], LOOP_AHEAD)

    def _corner(self, kart):
        """Signed turn of the route over the next CORNER_AHEAD units, in the direction the mode
        drives (positive = right)."""
        lane = self.lane if self.mode == RACE else self.track.main
        _, _, d = lane.nearest(kart["location"])
        s = -1.0 if self.mode == WRONG_WAY or (self.mode == WANDER and self.wander_flip) else 1.0

        def heading(x):
            return (lane.point_at(x + 20 * s) - lane.point_at(x - 20 * s))[[0, 2]]

        return ground_angle(heading(d), heading(d + s * CORNER_AHEAD))

    def _start_mode(self, mode, kart):
        self.mode = mode
        self.mode_left = self._mode_steps(mode)
        self.drift_left = 0
        if mode == RACE:
            self._pick_lane()
        elif mode == WANDER:
            self.wander_offset = self.rng.uniform(*self.tune["road_offsets"])
            self.wander_flip = self.rng.random() < 0.2
        elif mode == EDGE:
            self.edge_side = self.rng.choice([-1.0, 1.0])
            self.edge_offset = self.rng.uniform(*self.tune["edge_offsets"][self.edge_side])
        elif mode == STOP:
            self.braking = True
            self.stopped_steps = 0
            self.stop_patience = int(self.rng.integers(15, 45))
            self.stop_steer = self.rng.choice([0.0, 0.0, self.rng.uniform(0.05, 0.4)])
        elif mode == IDLE:
            self.idle_keys = np.zeros(len(ACTION_KEYS), np.uint8)
            choice = self.rng.integers(3)  # 0 coast, 1 brake/reverse, 2 reverse while turning
            if choice >= 1:
                self.idle_keys[DOWN] = 1
            if choice == 2:
                self.idle_keys[self.rng.choice([LEFT, RIGHT])] = 1

    def _mode_steps(self, mode):
        lo, hi = MODE_SECONDS[mode]
        return max(1, int(self.rng.uniform(lo, hi) * self.fps))

    def _aim_point(self, kart):
        """(x, z) the driver steers toward."""
        loc = kart["location"]
        if self.mode == WANDER:
            # Most of the course borders water, so wandering off anywhere means falling in
            # every few seconds. Wander across the road instead: aim beside the route at
            # a sideways offset that drifts between its edges, now and then turning back.
            self.wander_offset = np.clip(self.wander_offset + self.rng.normal(0, 0.08), *self.tune["road_offsets"])
            if self.rng.random() < 0.005:
                self.wander_flip = not self.wander_flip
        lane = self.lane if self.mode == RACE else self.track.main
        i, _, d = lane.nearest(loc)
        backwards = self.mode == WRONG_WAY or (self.mode == WANDER and self.wander_flip)
        escaping = self.escape_left > 0 and self.reverse_left == 0
        if escaping:
            self.escape_left -= 1
        target = lane.point_at(d + (-1 if backwards else 1) * (ESCAPE_LOOKAHEAD if escaping else self.lookahead))[
            [0, 2]
        ]
        side = (
            None if escaping else {EDGE: self.edge_side * self.edge_offset, WANDER: self.wander_offset}.get(self.mode)
        )
        if side is not None:
            tan = lane.tangent(i)
            right = np.array([-tan[1], tan[0]])  # cross(tan, right) > 0
            target = target + side * self.track.half_width[i] * right
        return target

    def _reverse_keys(self, kart):
        """Hold B to reverse, steering opposite so the nose swings toward the aim point."""
        keys = np.zeros(len(ACTION_KEYS), np.uint8)
        keys[DOWN] = 1
        angle = self._heading_error(kart)
        if abs(angle) > 0.1:
            keys[LEFT if angle > 0 else RIGHT] = 1
        return keys

    def _random_keys(self):
        keys = np.zeros(len(ACTION_KEYS), np.uint8)
        keys[UP] = self.rng.random() < 0.6
        keys[DOWN] = self.rng.random() < 0.2
        keys[self.rng.choice([LEFT, RIGHT])] = self.rng.random() < 0.7
        keys[DRIFT] = self.rng.random() < 0.2
        return keys

    def _heading_error(self, kart):
        if self.lane.vertical and self._in_loop(kart):
            # On a road standing on end left and right are the road's, not the map's.
            up, th = np.asarray(kart["up"], np.float64), kart["heading"]
            ahead = tilted(np.array([np.sin(th), 0.0, np.cos(th)]), up)
            to = self.lane.point_at(self.lane.nearest(kart["location"])[2] + self.lookahead) - kart["location"]
            return float(np.arctan2(to @ np.cross(ahead, up), to @ ahead))
        to = self._aim_point(kart) - kart["location"][[0, 2]]
        return ground_angle(kart["forward"][[0, 2]], to)
