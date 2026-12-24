"""Free cameras for the race: FreeCamera, a smooth, random path around the track and the karts, and
NoClipCamera, a spectator flying anywhere over the course.

FreeCamera's path is a chain of segments, each a few seconds of one behaviour:
    orbit     circle a kart, looking at it
    trail     hold an offset from a kart in its own frame (behind, beside, ahead, low or high)
    flyby     fly along the course, either way, at a height and a sideways offset
    tv        sit at a point beside the course and turn to the nearest kart
    overhead  hover high above a kart, looking down
Each segment gives a wanted eye and look-at target per step. The camera follows them through a
critically damped spring with a speed cap, in the frame of the kart the segment follows (or of
the world), so it keeps up with that kart and changes of segment, kart or offset are smooth.
The eye stays CLEARANCE above the road it is over, and leaves the road's width only when it is
high (the course is walled and bordered by cliffs and water).
"""

from dataclasses import dataclass

import numpy as np

MODES = ("orbit", "trail", "flyby", "tv", "overhead")
ORBIT, TRAIL, FLYBY, TV, OVERHEAD = range(len(MODES))
MODE_MIX = np.array([0.25, 0.30, 0.20, 0.15, 0.10])
SEGMENT_SECONDS = (3.0, 10.0)
CLEARANCE = 25.0  # minimum height of the wanted eye above the road under it
HIGH = 150.0  # above this height over the road, the eye may leave the road's width
WIDE = 3.0  # how far off the route a high eye may go, in road half-widths
NARROW = 1.2  # and a low one
SPRING_SECONDS = 0.6  # time constant of the eye and target springs
MAX_EYE_SPEED = 90.0  # units per step relative to the anchor (top kart speed is about 30)
TELEPORT = 300.0  # a kart moving this far in one step was put back on the track


@dataclass
class Segment:
    mode: int
    steps: int
    kart: int
    radius: float = 0.0
    height: float = 0.0
    angle: float = 0.0
    rate: float = 0.0  # radians per step (orbit) or route units per step (flyby)
    side: float = 0.0  # sideways offset in road half-widths
    point: np.ndarray | None = None  # tv: the eye; flyby: distance along the route
    look_ahead: float = 0.0


class FreeCamera:
    """The eye and the target each spring toward their wanted point in the frame of an anchor: the
    kart the segment follows, or the world. Following a kart then has no lag, and a change of
    segment, kart or anchor is smooth, as each point starts from where it was."""

    def __init__(self, track, rng, steps_per_second):
        self.track = track
        self.rng = rng
        self.fps = steps_per_second
        self.eye = self.target = None  # world points
        self.eye_v = np.zeros(3)
        self.target_v = np.zeros(3)
        self.segment = None
        self.anchors = (None, None)  # kart index or None (world) of the eye and the target
        self.last = None  # kart positions at the last step

    def step(self, karts, forwards):
        """karts (8, 3) positions and forwards (8, 3) unit headings -> (eye, target, mode)."""
        karts = np.asarray(karts, np.float64)
        if self.segment is None or self.segment.steps <= 0:
            self.segment = self._new_segment(karts)
        s = self.segment
        s.steps -= 1
        eye, target = self._wanted(s, karts, forwards)
        eye = self._constrain(eye)  # on the wanted eye only, so the path itself stays smooth
        if self.eye is None:
            self.eye, self.target = eye, target
        else:
            anchors = self._anchors(s)
            moved = karts - self.last
            jumped = np.linalg.norm(moved, axis=1) > TELEPORT  # Lakitu puts a kart back

            def anchor_velocity(a):
                return moved[a] if a is not None and not jumped[a] else np.zeros(3)

            # Each point rides along with its anchor; on a change of anchor its spring velocity
            # is carried over into the new anchor's frame, so the motion stays continuous.
            points, velocities = [self.eye, self.target], [self.eye_v, self.target_v]
            for which in (0, 1):
                old, new = self.anchors[which], anchors[which]
                if old != new:
                    velocities[which] = velocities[which] + anchor_velocity(old) - anchor_velocity(new)
                points[which] = points[which] + anchor_velocity(new)
            self.anchors = anchors
            self.eye, self.eye_v = self._spring(points[0], velocities[0], eye, MAX_EYE_SPEED)
            self.target, self.target_v = self._spring(points[1], velocities[1], target, None)
        self.last = karts
        return self.eye.copy(), self.target.copy(), s.mode

    def _anchors(self, s):
        if s.mode in (ORBIT, TRAIL, OVERHEAD):
            return s.kart, s.kart
        if s.mode == TV:
            return None, s.kart
        return None, None

    def _new_segment(self, karts):
        rng = self.rng
        mode = int(rng.choice(len(MODES), p=MODE_MIX))
        s = Segment(mode, int(rng.uniform(*SEGMENT_SECONDS) * self.fps), int(rng.integers(len(karts))))
        if mode == ORBIT:
            s.radius = rng.uniform(40, 250)
            s.height = rng.uniform(15, 150)
            s.angle = rng.uniform(0, 2 * np.pi)
            s.rate = rng.choice([-1, 1]) * rng.uniform(0.2, 1.0) / self.fps
        elif mode == TRAIL:
            s.radius = rng.uniform(30, 300)
            s.height = rng.uniform(5, 200)
            s.angle = rng.uniform(0, 2 * np.pi)  # 0 = behind the kart
            s.look_ahead = rng.uniform(0, 150)
        elif mode == FLYBY:
            loop = self.track.main
            _, _, d = loop.nearest(karts[s.kart])
            s.point = np.array([d + rng.uniform(-300, 300)])
            # mostly with the race at about kart speed (30 per step), so karts stay around
            s.rate = (1 if rng.random() < 0.75 else -1) * rng.uniform(15, 40)
            s.height = rng.uniform(50, 300)  # lower, it flies through the piers' roofs
            s.side = rng.uniform(-0.8, 0.8)
        elif mode == TV:
            loop = self.track.main
            _, _, d = loop.nearest(karts[s.kart])
            d += rng.uniform(100, 600)  # ahead of the kart, so it drives past
            s.point = self._beside_route(d, rng.uniform(-1.5, 1.5), rng.uniform(30, 200))
            s.steps = min(s.steps, int(6 * self.fps))
        elif mode == OVERHEAD:
            s.height = rng.uniform(300, 800)
            s.look_ahead = rng.uniform(0, 200)
        return s

    def _wanted(self, s, karts, forwards):
        kart, fwd = karts[s.kart], forwards[s.kart]
        if s.mode == ORBIT:
            s.angle += s.rate
            eye = kart + np.array([np.cos(s.angle) * s.radius, s.height, np.sin(s.angle) * s.radius])
            return eye, kart
        if s.mode == TRAIL:
            s.angle += self.rng.normal(0, 0.01)
            back = -_flat(fwd)
            right = np.array([-back[2], 0.0, back[0]])
            offset = (np.cos(s.angle) * back + np.sin(s.angle) * right) * s.radius
            return kart + offset + np.array([0.0, s.height, 0.0]), kart + _flat(fwd) * s.look_ahead
        if s.mode == FLYBY:
            s.point[0] += s.rate
            eye = self._beside_route(s.point[0], s.side, s.height)
            near = karts[np.argmin(np.linalg.norm(karts - eye, axis=1))]
            if np.linalg.norm(near - eye) < 600:
                return eye, near
            return eye, self.track.main.point_at(s.point[0] + np.sign(s.rate) * 300)
        if s.mode == TV:
            return s.point.copy(), kart
        target = kart + _flat(fwd) * s.look_ahead  # overhead
        return kart + np.array([0.0, s.height, 0.0]) - _flat(fwd) * 60, target

    def _beside_route(self, d, side, height):
        loop = self.track.main
        p = loop.point_at(d)
        i, _, _ = loop.nearest(p)
        tan = loop.tangent(i)
        right = np.array([-tan[1], 0.0, tan[0]])
        return p + side * self.track.half_width[i] * right + np.array([0.0, height, 0.0])

    def _constrain(self, eye):
        """Keep the eye above the road and, unless high, within the road's width."""
        loop = self.track.main
        i, t, _ = loop.nearest(eye)
        a = loop.pts[i]
        b = loop.pts[(i + 1) % len(loop.pts)]
        on_route = a + t * (b - a)
        ground = on_route[1]
        eye = eye.copy()
        eye[1] = max(eye[1], ground + CLEARANCE)
        width = WIDE if eye[1] - ground > HIGH else NARROW
        side = eye[[0, 2]] - on_route[[0, 2]]
        limit = width * self.track.half_width[i]
        dist = np.linalg.norm(side)
        if dist > limit:
            eye[[0, 2]] = on_route[[0, 2]] + side * (limit / dist)
        return eye

    def _spring(self, x, v, goal, max_speed):
        """One step of a critically damped spring from x (velocity v) toward goal."""
        w = 2.0 / (SPRING_SECONDS * self.fps)
        v = v + (w * w * (goal - x) - 2 * w * v)
        if max_speed is not None:
            speed = np.linalg.norm(v)
            if speed > max_speed:
                v = v * (max_speed / speed)
        return x + v, v


NOCLIP_MODES = ("fly", "look", "watch")
FLY, LOOK, WATCH = range(len(NOCLIP_MODES))
NOCLIP_MODE_MIX = np.array([0.50, 0.12, 0.38])  # of the segments; a flight that meets a wall ends early
NOCLIP_SECONDS = (2.0, 6.0)
NOCLIP_NEAR_ROAD = 0.65  # share of the segments that start near the road
NOCLIP_AT_COURSE = 0.75  # share that start looking at the course; the others look anywhere, the sky included
NOCLIP_MARGIN = 400.0  # how far past the route's own extent it flies
NOCLIP_CEILING = 900.0  # and above the route's highest point
NOCLIP_CLEARANCE = 15.0  # distance kept from walls and floors
NOCLIP_PITCH = np.radians((-85.0, 60.0))
# The directions looked in for surfaces around the eye: the 6 axes and the 8 diagonals between them.
AROUND = np.array([v for v in np.ndindex(3, 3, 3) if sum(x != 1 for x in v) in (1, 3)], np.float64) - 1
AROUND /= np.linalg.norm(AROUND, axis=1, keepdims=True)


class NoClipCamera:
    """The camera of a spectator who flies through the course with the keys and the mouse, looking anywhere:

        fly    move and turn, mostly forwards, up to twice a kart's speed
        look   stay about where it is and look around
        watch  follow a kart with the eyes while moving

    A path is a chain of segments. Each starts at a new place, so a race's worth of them covers the course: most
    near the road, at a kart's height or above, the others anywhere over the course. The eye passes the
    invisible walls that keep karts in, and never goes through a wall or a floor, nor where the nearest surface
    in some direction is seen from behind (inside a building, under the road): the game draws nothing sensible there."""

    def __init__(self, track, surfaces, rng, steps_per_second):
        self.track, self.surfaces, self.rng, self.fps = track, surfaces, rng, steps_per_second
        pts = track.main.pts
        self.low = pts.min(0) - [NOCLIP_MARGIN, 0.0, NOCLIP_MARGIN]
        self.high = pts.max(0) + [NOCLIP_MARGIN, NOCLIP_CEILING, NOCLIP_MARGIN]
        self.left = 0  # steps left in the segment

    def step(self, karts, forwards):
        """karts (8, 3) positions -> (eye, target, mode), as FreeCamera.step."""
        karts = np.asarray(karts, np.float64)
        if self.left > 0:
            self.yaw += self.yaw_rate
            self.pitch += self.pitch_rate
            if not NOCLIP_PITCH[0] < self.pitch < NOCLIP_PITCH[1]:
                self.pitch = float(np.clip(self.pitch, *NOCLIP_PITCH))
                self.pitch_rate = -self.pitch_rate
            move = _direction(self.yaw + self.course, self.climb) * self.speed
            blocked = self.surfaces.cast(self.eye, move[None])[0][0] <= 1.0 if self.speed > 0 else False
            if blocked or not self._clear(self.eye + move):
                self.left = 0
            else:
                self.eye = self.eye + move
        if self.left <= 0:
            self._new_segment(karts)
        self.left -= 1
        if self.mode == WATCH:
            return self.eye.copy(), karts[self.kart].copy(), self.mode
        return self.eye.copy(), self.eye + 100.0 * _direction(self.yaw, self.pitch), self.mode

    def _new_segment(self, karts):
        rng = self.rng
        self.mode = int(rng.choice(len(NOCLIP_MODES), p=NOCLIP_MODE_MIX))
        self.left = int(rng.uniform(*NOCLIP_SECONDS) * self.fps)
        self.eye = self._place()
        if rng.random() < NOCLIP_AT_COURSE:
            # A piece of the road: the nearest of a few, so that it is seldom far away.
            loop = self.track.main
            to = np.stack([loop.point_at(d) for d in rng.uniform(0, loop.length, 4)]) - self.eye
            to = to[np.linalg.norm(to, axis=1).argmin()]
            self.yaw, self.pitch = np.arctan2(to[0], to[2]), np.arctan2(to[1], np.hypot(to[0], to[2]))
        else:
            self.yaw, self.pitch = rng.uniform(-np.pi, np.pi), rng.normal(-0.2, 0.45)
        self.pitch = float(np.clip(self.pitch, *NOCLIP_PITCH))
        turning = {FLY: 0.5, LOOK: 1.2, WATCH: 0.0}[self.mode]  # radians per second
        self.yaw_rate = rng.normal(0, turning) / self.fps
        self.pitch_rate = rng.normal(0, turning / 4) / self.fps
        # Where it moves to, against where it looks: mostly forwards, else sideways or backwards.
        self.course = rng.normal(0, 0.3) if rng.random() < 0.7 else rng.uniform(-np.pi, np.pi)
        self.climb = rng.normal(0, 0.25)
        self.speed = rng.uniform(5, 60) if self.mode != LOOK else rng.uniform(0, 3)  # units per step
        # The kart it watches: one of the three nearest, so that it is more than a dot.
        self.kart = int(rng.choice(np.argsort(np.linalg.norm(karts - self.eye, axis=1))[:3]))

    def _place(self):
        """A place for the eye with nothing solid around it."""
        for _ in range(500):
            loop = self.track.main
            d = self.rng.uniform(0, loop.length)
            road = loop.point_at(d)
            if self.rng.random() < NOCLIP_NEAR_ROAD:
                half = self.track.half_width[loop.nearest(road)[0]]
                angle, off = self.rng.uniform(-np.pi, np.pi), half * 2 * np.sqrt(self.rng.random())
                height = np.exp(self.rng.uniform(np.log(20), np.log(300)))
                eye = road + [np.sin(angle) * off, height, np.cos(angle) * off]
            else:
                eye = self.rng.uniform(self.low, self.high)
            if self._clear(eye):
                return eye
        raise RuntimeError(f"found no place for the camera over {self.track.name}")

    def _clear(self, eye):
        if (eye < self.low).any() or (eye > self.high).any():
            return False
        distance, front = self.surfaces.cast(eye, AROUND)
        return bool(front.all() and distance.min() > NOCLIP_CLEARANCE)


def _direction(yaw, pitch):
    return np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])


def _flat(v):
    """Unit vector of v in the ground plane."""
    f = np.array([v[0], 0.0, v[2]], np.float64)
    return f / (np.linalg.norm(f) + 1e-9)
