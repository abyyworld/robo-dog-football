"""Self-localisation and opponent detection, as the real robots would have to do it.

Nothing here reads the robots' true positions except to simulate the sensors:

- Lidar: MuJoCo ray casts from each robot's lidar, a level 360 degree ring of returns
  (the Go2's L1 on its head; the A2 has a front and a rear lidar). Returns from the robot's
  own body are masked out, as real robots do; the rest have 2 cm range noise.
- Leg odometry: the walking controller's own estimate of how far the body moved, with a
  per-robot scale error and noise that grows with speed (feet slip), and a gyro yaw drift.
- Particle filter (Monte Carlo localisation): 400 guesses of the robot's (x, y, heading).
  Odometry moves them; each lidar scan scores them against a map of the boards and goals
  (likelihood field); the camera's view of the coloured goal nets breaks the pitch's
  180 degree symmetry, which the lidar alone cannot.
- Kidnapped robot: when scans suddenly fit the best guesses much worse than they used to
  (the robot was carried, or slipped), random guesses are spread over the whole pitch
  (augmented MCL, Thrun et al., Probabilistic Robotics ch. 8), and the filter converges again.
  At kickoff the game controller tells each robot it has been placed in its own half, so the
  guesses are reset over that half with any heading.
- Opponent: lidar points that do not fit the map are clustered; the largest cluster is the
  other robot. Its heading comes from the cluster's long axis and its motion.
"""

import numpy as np

from .scene import BALL_RADIUS, GOAL_DEPTH, GOAL_HALF_WIDTH, HALF_LENGTH, HALF_WIDTH

L, W, G, D = HALF_LENGTH, HALF_WIDTH, GOAL_HALF_WIDTH, GOAL_DEPTH

# sensors (EST where nothing is published)
LIDAR_RAYS = 360          # one return per degree in the level ring
LIDAR_RANGE = 12.0        # m (the L1 reaches 30 m; the pitch is 8 m long)
LIDAR_NOISE = 0.02        # m, L1 range accuracy +-2 cm
LIDAR_HZ = 10.0
LIDAR_MOUNT = {"go2": [[0.28, 0.0]], "a2": [[0.38, 0.0], [-0.38, 0.0]]}
# the lidars are 3D (the L1 covers 360 x 90 degrees); the filter uses the slice of each scan
# at this height above the ground, levelled with the IMU, which cuts the boards, the goal nets
# and the other robot's body or legs and passes over the ball
SLICE_Z = 0.25
ODO_SCALE = 0.05          # leg odometry distance error, up to +-5 % per robot
ODO_NOISE = 0.08          # extra noise, fraction of the distance moved (foot slip)
ODO_YAW_BIAS = 0.004      # rad/s gyro yaw drift left after calibration (about 14 deg per minute)
ODO_YAW_NOISE = 0.05      # fraction of the turn
LIDAR_KEEP = 0.35         # the L1 scans in a sparse, uneven (non-repetitive) pattern: only about a
                          # third of the directions get a return in the 25 cm slice each scan (EST)
NET_PASS = 0.6            # goal nets are mostly holes: chance a beam goes through (EST)
GOAL_BEARING_NOISE = 0.05  # rad, bearing of a goal net seen by the camera

# particle filter
N_PARTICLES = 400          # when the robot knows roughly where it is
N_GLOBAL = 5000            # while it is lost (after kickoff placement or being moved)
N_BEAMS = 180              # lidar beams used per update (subsampled)
N_BEAMS_GLOBAL = 90        # fewer while the filter has many guesses
ROUGHEN = (0.02, 0.02, 0.01)  # m, m, rad: jitter after resampling, keeps the guesses varied
GLOBAL_TRIES, GLOBAL_KEEP = 20000, 1500   # global search when a kidnap is suspected
MIRROR = 0.02              # share of guesses kept on the mirror image (pitch turned round), so
                           # the goal colours can always correct a robot that has the ends swapped
SIGMA_HIT = 0.08           # m, scan point to map distance tolerance once locked on
SIGMA_GLOBAL = 0.35        # m, looser while lost, so near-misses still score well (annealing)
Z_RAND = 0.05              # chance of a point the map cannot explain (the other robot, noise)
BEAM_POWER = 0.25          # scan points are not independent: soften their combined weight
A_SLOW, A_FAST = 0.01, 0.3  # augmented MCL averages of scan fit
OPP_GAP = 0.18             # m, a point this far from any wall is not the map


def _segments():
    """Inner faces of the boards and the goal nets, as 2D segments ((x0, y0), (x1, y1))."""
    s = []
    for y in (-W, W):
        s.append(((-L - 0.1, y), (L + 0.1, y)))           # side boards
    for x in (-L, L):
        for sy in (-1, 1):
            s.append(((x, sy * G), (x, sy * W)))            # end boards beside the goal
        xb = x + np.sign(x) * D
        s.append(((xb, -G), (xb, G)))                       # back of the net
        for sy in (-1, 1):
            s.append(((x, sy * G), (xb, sy * G)))           # side of the net
    return np.array(s, float)


class PitchMap:
    """Distance from any point to the nearest board or net (a likelihood field)."""

    RES = 0.02

    def __init__(self):
        self.x0, self.y0 = -L - 1.2, -W - 1.0
        nx = int((2 * (L + 1.2)) / self.RES) + 1
        ny = int((2 * (W + 1.0)) / self.RES) + 1
        xs = self.x0 + np.arange(nx) * self.RES
        ys = self.y0 + np.arange(ny) * self.RES
        P = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)      # (nx, ny, 2)
        dist = np.full((nx, ny), np.inf)
        for a, b in _segments():
            ab = b - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            dist = np.minimum(dist, np.linalg.norm(P - (a + t[..., None] * ab), axis=-1))
        self.dist = dist.astype(np.float32)
        self.shape = np.array(dist.shape)

    def lookup(self, xy):
        i = np.clip(((xy[..., 0] - self.x0) / self.RES).astype(int), 0, self.shape[0] - 1)
        j = np.clip(((xy[..., 1] - self.y0) / self.RES).astype(int), 0, self.shape[1] - 1)
        d = self.dist[i, j]
        outside = ((xy[..., 0] < self.x0) | (xy[..., 0] > -self.x0)
                   | (xy[..., 1] < self.y0) | (xy[..., 1] > -self.y0))
        return np.where(outside, 1.0, d)


_MAP = None


def pitch_map():
    global _MAP
    if _MAP is None:
        _MAP = PitchMap()
    return _MAP


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rot(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], -1)


class ParticleFilter:
    def __init__(self, rng, n=N_PARTICLES):
        self.rng = rng
        self.n = n
        self.map = pitch_map()
        self.p = np.zeros((n, 3))
        self.w = np.full(n, 1.0 / n)
        self.w_slow = self.w_fast = None
        self.est = np.zeros(3)
        self.spread = 0.0
        self.sure_for = 0.0       # seconds the estimate has been tight
        self.last_search = -1e9
        self.clock = 0.0

    # ---- initialisation ----
    def _random(self, k, half=None):
        r = self.rng
        x = r.uniform(-L + 0.2, L - 0.2, k)
        if half is not None:            # -1: x < 0 half, +1: x > 0 half
            x = half * r.uniform(0.1, L - 0.2, k)
        return np.stack([x, r.uniform(-W + 0.2, W - 0.2, k), r.uniform(-np.pi, np.pi, k)], -1)

    def reset_half(self, half):
        """Game controller: the robot has been placed somewhere in its own half."""
        self.n = N_GLOBAL
        self.sure_for = 0.0
        self.p = self._random(self.n, half)
        self.w = np.full(self.n, 1.0 / self.n)
        self.w_slow = self.w_fast = None

    def reset_at(self, pose, sd=(0.05, 0.05, 0.03)):
        self.n = N_PARTICLES
        self.p = np.asarray(pose) + self.rng.normal(0, 1, (self.n, 3)) * np.array(sd)
        self.w = np.full(self.n, 1.0 / self.n)
        self.est = np.asarray(pose, float).copy()

    # ---- motion ----
    def predict(self, dxy, dyaw):
        """Odometry since the last call: body-frame displacement and turn."""
        k = self.n
        g = self.rng.normal
        step = np.linalg.norm(dxy)
        noisy = dxy + g(0, 1, (k, 2)) * (0.1 * step + 0.003)
        self.p[:, :2] += _rot(noisy, self.p[:, 2])
        self.p[:, 2] = _wrap(self.p[:, 2] + dyaw + g(0, 1, k) * (0.1 * abs(dyaw) + 0.004))
        e = self.est
        e[:2] += _rot(dxy, e[2])
        e[2] = _wrap(e[2] + dyaw)

    # ---- measurements ----
    def _score(self, poses, pts, sigma=SIGMA_HIT):
        world = poses[:, None, :2] + _rot(pts[None], poses[:, None, 2])
        d = self.map.lookup(world)
        ph = (1 - Z_RAND) * np.exp(-0.5 * (d / sigma) ** 2) + Z_RAND
        return BEAM_POWER * np.log(ph).sum(1), ph

    def global_search(self, pts):
        """Score many random poses against this scan and add the best as new guesses
        (sensor resetting: where could the robot be, given what it sees now?)."""
        sub = pts[self.rng.choice(len(pts), min(60, len(pts)), replace=False)]
        cand = self._random(GLOBAL_TRIES)
        ll, _ = self._score(cand, sub, SIGMA_GLOBAL)
        top = cand[np.argsort(ll)[-GLOBAL_KEEP:]]
        keep = self.p[self.rng.choice(self.n, N_GLOBAL - GLOBAL_KEEP, p=self.w)]
        self.p = np.concatenate([keep, top])
        self.n = N_GLOBAL
        self.w = np.full(self.n, 1.0 / self.n)
        self.sure_for = 0.0

    def update_scan(self, pts):
        """pts: (k, 2) lidar points in the robot's body frame (level)."""
        self.clock += 0.1
        if len(pts) < 10:
            return
        if self.w_slow and self.w_fast < 0.85 * self.w_slow and self.clock - self.last_search > 1.0:
            self.global_search(pts)
            self.last_search = self.clock
        nb = N_BEAMS if self.n <= N_PARTICLES else N_BEAMS_GLOBAL
        if len(pts) > nb:
            pts = pts[self.rng.choice(len(pts), nb, replace=False)]
        sigma = SIGMA_HIT if self.n <= N_PARTICLES else SIGMA_GLOBAL
        ll, ph = self._score(self.p, pts, sigma)
        if sigma != SIGMA_HIT:          # the fit used for kidnap detection always uses the tight tolerance
            _, ph = self._score(self.p, pts)
        # how well the scan fits on average: drops sharply when the robot has been moved
        fit = float(np.sum(self.w * ph.mean(1)))
        if self.w_slow is None:
            self.w_slow = self.w_fast = fit
        self.w_slow += A_SLOW * (fit - self.w_slow)
        self.w_fast += A_FAST * (fit - self.w_fast)
        self.w *= np.exp(ll - ll.max())
        self._normalise()
        self._resample()

    def update_goal(self, colour_sign, bearing):
        """The camera sees the goal net of the team at x = colour_sign * L, at this bearing
        (body frame, radians, left positive)."""
        gx = colour_sign * (L + D / 2)
        exp = _wrap(np.arctan2(0.0 - self.p[:, 1], gx - self.p[:, 0]) - self.p[:, 2])
        e = _wrap(bearing - exp)
        like = 0.9 * np.exp(-0.5 * (e / (GOAL_BEARING_NOISE + 0.05)) ** 2) + 0.1 * 0.05
        self.w *= like
        self._normalise()

    def _normalise(self):
        s = self.w.sum()
        if not np.isfinite(s) or s <= 0:
            self.w[:] = 1.0 / self.n
        else:
            self.w /= s

    def _resample(self):
        neff = 1.0 / np.sum(self.w ** 2)
        inject = 0.0
        if self.w_slow:
            inject = min(0.25, max(0.0, 1.0 - self.w_fast / self.w_slow))
        self._estimate()
        # many guesses while lost (spread out, or a kidnap suspected), few once it has been
        # sure for a second
        lost = self.spread > 0.4 or inject > 0.05
        self.sure_for = 0.0 if lost else self.sure_for + 0.1
        n_new = N_PARTICLES if self.sure_for >= 1.0 else N_GLOBAL
        if neff > self.n / 2 and inject < 0.02 and n_new == self.n:
            return
        u = (self.rng.random() + np.arange(n_new)) / n_new
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), self.n - 1)
        self.p = self.p[idx] + self.rng.normal(0, 1, (n_new, 3)) * np.array(ROUGHEN)
        self.p[:, 2] = _wrap(self.p[:, 2])
        self.n = n_new
        k = int(round(inject * n_new))
        if k:
            self.p[self.rng.choice(n_new, k, replace=False)] = self._random(k)
        mi = self.rng.choice(n_new, int(MIRROR * n_new), replace=False)
        self.p[mi] = np.stack([-self.p[mi, 0], -self.p[mi, 1], _wrap(self.p[mi, 2] + np.pi)], -1)
        self.w = np.full(n_new, 1.0 / n_new)
        self._estimate(use_best=False)

    def _near(self, c):
        return (np.linalg.norm(self.p[:, :2] - c[:2], axis=1) < 0.5) & \
               (np.abs(_wrap(self.p[:, 2] - c[2])) < 0.5)

    def _estimate(self, use_best=True):
        # the estimate follows the cluster of guesses holding the most weight: the best single
        # guess, the previous estimate (moved by odometry), or their mirror images. Right after
        # resampling all weights are equal, so then only the previous estimate counts.
        use_best = use_best and np.ptp(self.w) > 1e-12 * self.w.max()
        cands = ([self.p[np.argmax(self.w)]] if use_best else []) + [self.est]
        cands += [np.array([-c[0], -c[1], _wrap(c[2] + np.pi)]) for c in cands]
        masks = [self._near(c) for c in cands]
        near = masks[int(np.argmax([self.w[m].sum() for m in masks]))]
        w = self.w * near
        w = w / w.sum() if w.sum() > 0 else self.w
        xy = np.sum(self.p[:, :2] * w[:, None], 0)
        yaw = np.arctan2(np.sum(w * np.sin(self.p[:, 2])), np.sum(w * np.cos(self.p[:, 2])))
        self.est = np.array([xy[0], xy[1], yaw])
        self.spread = float(np.sqrt(np.sum(self.w * np.sum((self.p[:, :2] - xy) ** 2, 1))))


class OpponentTracker:
    """The other robot, from lidar points that the map does not explain."""

    def __init__(self):
        self.pos = np.zeros(2)
        self.yaw = 0.0
        self.vel = np.zeros(2)
        self.t_seen = -1e9
        self.known = False

    def reset(self, pos, yaw):
        self.pos, self.yaw, self.vel, self.known = np.asarray(pos, float).copy(), float(yaw), np.zeros(2), True

    def update(self, t, pts_world, viewer_xy):
        if len(pts_world) >= 2:
            # cluster consecutive points (they come sorted by angle)
            gaps = np.linalg.norm(np.diff(pts_world, axis=0), axis=1) > 0.25
            labels = np.concatenate([[0], np.cumsum(gaps)])
            if len(labels) > 2 and np.linalg.norm(pts_world[0] - pts_world[-1]) < 0.25:
                labels[labels == labels[-1]] = 0          # the ring wraps round
            best = np.bincount(labels).argmax()
            c = pts_world[labels == best]
            if len(c) >= 2:
                centre = c.mean(0)
                look = centre - viewer_xy
                centre = centre + 0.12 * look / (np.linalg.norm(look) + 1e-9)   # we see its near side
                dt = t - self.t_seen
                if self.known and 0 < dt < 0.5 and np.linalg.norm(centre - self.pos) < 0.8:
                    self.vel = 0.6 * self.vel + 0.4 * (centre - self.pos) / dt
                    sp = np.linalg.norm(self.vel)
                    if sp > 2.0:
                        self.vel *= 2.0 / sp            # no robot here runs faster
                else:
                    self.vel = np.zeros(2)              # first sighting, or a jump: start over
                if len(c) >= 4:
                    ev, evec = np.linalg.eigh(np.cov(c.T))
                    if ev[1] > 2.0 * ev[0]:
                        ax = np.arctan2(evec[1, 1], evec[0, 1])
                        # the long axis is the body; pick the end that matches the motion or the old heading
                        ref = np.arctan2(self.vel[1], self.vel[0]) if np.linalg.norm(self.vel) > 0.3 else self.yaw
                        self.yaw = ax if abs(_wrap(ax - ref)) < np.pi / 2 else _wrap(ax + np.pi)
                elif np.linalg.norm(self.vel) > 0.3:
                    self.yaw = float(np.arctan2(self.vel[1], self.vel[0]))
                self.pos, self.t_seen, self.known = centre, t, True
                return True
        return False

    def predict(self, dt):
        self.pos = np.clip(self.pos + self.vel * dt, [-L - 0.3, -W], [L + 0.3, W])
        self.vel = self.vel * max(0.0, 1.0 - 0.5 * dt)


class Localizer:
    """Odometry, lidar, particle filter and opponent tracking for both robots of a match."""

    def __init__(self, model, data, robots, kinds, prefixes, rng):
        import mujoco
        self.mujoco = mujoco
        self.m, self.d = model, data
        self.robots, self.kinds, self.rng = robots, kinds, rng
        self.pf = [ParticleFilter(rng), ParticleFilter(rng)]
        self.opp = [OpponentTracker(), OpponentTracker()]
        own = []
        for p in prefixes:
            own.append(np.array([model.body(model.geom_bodyid[g]).name.startswith(p)
                                 for g in range(model.ngeom)]))
        self.own_geom = own
        self.net_geom = np.array([model.geom_bodyid[g] == 0 and abs(model.geom_rgba[g, 3] - 0.35) < 0.01
                                  for g in range(model.ngeom)])
        ang = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False)
        self.ang = ang
        # per-robot odometry errors (fixed for the match)
        self.scale = 1.0 + rng.uniform(-ODO_SCALE, ODO_SCALE, (2, 2))
        self.yaw_bias = rng.normal(0, ODO_YAW_BIAS, 2)
        self.odo = [np.zeros(3), np.zeros(3)]       # displacement since the last scan (body dx, dy, dyaw)
        self.est = [np.zeros(3), np.zeros(3)]       # current estimate (filter + odometry since)
        self.timer = 0.0
        self.time = 0.0
        self.goals = [[], []]                       # goal sightings to apply: (colour sign, bearing)
        self.stats = []                             # (time, robot, pos error, yaw error)

    # ---- resets ----
    def kickoff(self):
        for r in range(2):
            half = -1 if r == 0 else 1
            self.pf[r].reset_half(half)
            self.pf[r]._estimate()
            self.est[r] = self.pf[r].est.copy()
            self.odo[r][:] = 0
            other = 1 - r
            # the other robot starts in the other half, facing us
            self.opp[r].reset([-half * L * 0.45, 0.0], 0.0 if other == 0 else np.pi)
        self.timer = 0.0

    def start_known(self):
        """Robots switched on where they know they are (e.g. a known start spot)."""
        for r in range(2):
            pose = np.array(self.robots[r].pose())
            self.pf[r].reset_at(pose)
            self.est[r] = pose.copy()
            o = self.robots[1 - r].pose()
            self.opp[r].reset(o[:2], o[2])

    # ---- sensing ----
    def _scan(self, r):
        """Level lidar ring from robot r, body-frame points (k, 2), own body masked."""
        mj = self.mujoco
        x, y, yaw = self.robots[r].pose()
        pts = []
        for mount in LIDAR_MOUNT[self.kinds[r]]:
            mx, my = _rot(np.array(mount[:2]), yaw)
            origin = np.array([x + mx, y + my, SLICE_Z])
            dirs = np.stack([np.cos(self.ang + yaw), np.sin(self.ang + yaw), np.zeros(LIDAR_RAYS)], -1)
            gid = np.zeros(LIDAR_RAYS, np.int32)
            dist = np.zeros(LIDAR_RAYS)
            mj.mj_multiRay(self.m, self.d, origin, dirs.ravel(), None, 1, -1, gid, dist, None,
                           LIDAR_RAYS, LIDAR_RANGE)
            dist[gid < 0] = -1
            # rays that hit the robot itself: carry on from just past that point (a real
            # robot masks its own body out of the 3D scan)
            gid1 = np.zeros(1, np.int32)
            g0 = np.maximum(gid, 0)
            through = (gid >= 0) & (self.own_geom[r][g0] | (self.net_geom[g0] & (self.rng.random(LIDAR_RAYS) < NET_PASS)))
            for i in np.nonzero(through)[0]:
                start = dist[i]
                for _ in range(4):
                    pnt = origin + dirs[i] * (start + 0.005)
                    dd = mj.mj_ray(self.m, self.d, pnt, dirs[i], None, 1, -1, gid1)
                    if gid1[0] < 0:
                        dist[i], gid[i] = -1, -1
                        break
                    start += 0.005 + dd
                    if not (self.own_geom[r][gid1[0]] or (self.net_geom[gid1[0]] and self.rng.random() < NET_PASS)):
                        dist[i], gid[i] = start, gid1[0]
                        break
                else:
                    dist[i], gid[i] = -1, -1
            ok = (gid >= 0) & (dist > 0.05) & (dist < LIDAR_RANGE) & (self.rng.random(LIDAR_RAYS) < LIDAR_KEEP)
            hit = origin + dirs * dist[:, None]
            ok &= hit[:, 2] > 0.06                 # ground returns (bumps, crown) are filtered out
            dd = dist[ok] + self.rng.normal(0, LIDAR_NOISE, ok.sum())
            # body frame: from the mount, along the ray
            pts.append(np.array(mount[:2]) + dd[:, None] * np.stack([np.cos(self.ang[ok]), np.sin(self.ang[ok])], -1))
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    def add_goal_sighting(self, r, colour_sign, bearing):
        self.goals[r].append((colour_sign, bearing + self.rng.normal(0, GOAL_BEARING_NOISE)))

    def step(self, dt):
        """Call every control step."""
        self.time += dt
        g = self.rng.normal
        for r in range(2):
            rb = self.robots[r]
            v, wz = rb.base_vel()
            d = np.asarray(v) * self.scale[r] * dt
            d = d + g(0, 1, 2) * ODO_NOISE * np.linalg.norm(d)
            dyaw = (wz + self.yaw_bias[r]) * dt + g(0, ODO_YAW_NOISE * abs(wz) * dt + 1e-6)
            self.odo[r] += [d[0], d[1], dyaw]
            # current estimate: filter estimate plus odometry since the last scan
            e = self.est[r]
            e[:2] += _rot(d, e[2])
            e[2] = _wrap(e[2] + dyaw)
            self.opp[r].predict(dt)
        self.timer -= dt
        if self.timer > 0:
            return
        self.timer += 1.0 / LIDAR_HZ
        for r in range(2):
            pf = self.pf[r]
            dx, dy, dyaw = self.odo[r]
            pf.predict(np.array([dx, dy]), dyaw)
            self.odo[r][:] = 0
            pts = self._scan(r)
            pf.update_scan(pts)
            for cs, b in self.goals[r]:
                pf.update_goal(cs, b)
            self.goals[r] = []
            pf._estimate()
            self.est[r] = pf.est.copy()
            # opponent: points that do not fit the map, in the believed world frame
            world = self.est[r][:2] + _rot(pts, self.est[r][2])
            off = pf.map.lookup(world) > OPP_GAP
            inside = (np.abs(world[:, 0]) < L + 0.3) & (np.abs(world[:, 1]) < W - 0.05)
            cand = world[off & inside]
            self.opp[r].update(self.time, cand, self.est[r][:2])
            true = np.array(self.robots[r].pose())
            ot = np.array(self.robots[1 - r].pose())
            ov, _ = self.robots[1 - r].base_vel()
            ov = _rot(np.asarray(ov), ot[2])
            # time, robot, own position error, own heading error, opponent position error,
            # opponent heading error, opponent velocity error, own error vector (x, y, yaw)
            self.stats.append((self.time, r, float(np.linalg.norm(true[:2] - self.est[r][:2])),
                               float(abs(_wrap(true[2] - self.est[r][2]))),
                               float(np.linalg.norm(ot[:2] - self.opp[r].pos)),
                               float(abs(_wrap(ot[2] - self.opp[r].yaw))),
                               float(np.linalg.norm(ov - self.opp[r].vel)),
                               *(self.est[r] - true)))

    # ---- what the robot believes ----
    def pose(self, r):
        return self.est[r].copy()

    def opponent(self, r):
        o = self.opp[r]
        return np.array([o.pos[0], o.pos[1], o.yaw]), o.vel.copy()

    def to_belief(self, r, p_world, v_world=None):
        """A measurement made relative to the robot (camera), put into the frame the robot
        believes it is in."""
        true = np.array(self.robots[r].pose())
        e = self.est[r]
        dyaw = _wrap(e[2] - true[2])
        p = e[:2] + _rot(np.asarray(p_world)[:2] - true[:2], dyaw)
        if v_world is None:
            return p
        return p, _rot(np.asarray(v_world)[:2], dyaw)
