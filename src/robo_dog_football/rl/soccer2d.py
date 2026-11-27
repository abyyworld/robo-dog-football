"""Fast 2D football for training the player layer (thousands of matches in parallel, numpy).

Each robot is a body that follows a velocity command (vx, vy, wz) with the lag and limits
measured from the learned walkers in MuJoCo. The ball rolls with light rolling resistance and
gets hit by a few contact discs per robot (the Go2's head and feet; only the A2's feet, since
the ball fits under its body). Hit strength and ball friction are randomised so the policy
does not rely on one exact contact model.
"""

import numpy as np

from ..realism import BALL, NOISE, VISION, BallTracker, ball_visible
from ..scene import BALL_RADIUS, GOAL_HALF_WIDTH, HALF_LENGTH, HALF_WIDTH

L, W, G, RB = HALF_LENGTH, HALF_WIDTH, GOAL_HALF_WIDTH, BALL_RADIUS

# per kind: 0 = Go2, 1 = A2
MAX_FWD = np.array([1.35, 1.6])
MAX_BACK = 0.5
MAX_SIDE = 0.5
MAX_YAW = 2.0
BODY_R = np.array([0.30, 0.40])            # robot-robot collision radius
# contact discs in the body frame: (x, y, r)
DISCS = [
    np.array([[0.30, 0.0, 0.06], [0.19, 0.14, 0.03], [0.19, -0.14, 0.03],
              [-0.19, 0.14, 0.03], [-0.19, -0.14, 0.03]]),
    np.array([[0.26, 0.20, 0.04], [0.26, -0.20, 0.04], [-0.26, 0.20, 0.04],
              [-0.26, -0.20, 0.04], [0.26, 0.20, 0.04]]),   # pad to same count
]
DISCS = np.stack(DISCS)                     # (2 kinds, 5, 3)

OBS_DIM = 30   # 28 game-state numbers + (ball seen now, time since seen)
ACT_DIM = 3


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return c, s


def to_body(vec, yaw):
    c, s = rot(yaw)
    return np.stack([c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1]], -1)


def to_world(vec, yaw):
    c, s = rot(yaw)
    return np.stack([c * vec[..., 0] - s * vec[..., 1], s * vec[..., 0] + c * vec[..., 1]], -1)


class Soccer2D:
    dt = 0.1
    substeps = 5
    max_steps = 300      # 30 s

    def __init__(self, n, seed=0, realistic=True):
        self.n = n
        self.realistic = realistic
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((n, 2, 2))
        self.yaw = np.zeros((n, 2))
        self.vb = np.zeros((n, 2, 3))      # actual body velocity (vx, vy, wz)
        self.vs = np.zeros((n, 2, 3))      # slew-limited command
        self.cmd = np.zeros((n, 2, 3))
        self.ball = np.zeros((n, 2))
        self.bvel = np.zeros((n, 2))
        self.kind = np.zeros((n, 2), dtype=int)
        self.steps = np.zeros(n, dtype=int)
        self.last_act = np.zeros((n, 2, 3))
        self.kick_gain = np.ones(n)
        self.ball_dec = np.ones(n)
        self.ball_drag = np.zeros(n)
        self.seen_pos = np.zeros((n, 2, 2))
        self.seen_yaw = np.zeros((n, 2))
        self.seen_vel = np.zeros((n, 2, 2))
        self.seen_ball = np.zeros((n, 2))
        self.seen_bvel = np.zeros((n, 2))
        self.track = BallTracker((n, 2), self.rng)   # each robot's belief about the ball
        self.tau = np.ones(n)
        self.score = np.zeros((n, 2))
        self.reset(np.arange(n))

    def reset(self, idx):
        k = len(idx)
        if k == 0:
            return
        r = self.rng
        self.kind[idx, 0] = r.integers(0, 2, k)
        self.kind[idx, 1] = r.integers(0, 2, k)
        self.pos[idx, 0] = np.stack([r.uniform(-0.6, -0.3, k) * L, r.uniform(-0.8, 0.8, k)], -1)
        self.pos[idx, 1] = np.stack([r.uniform(0.3, 0.6, k) * L, r.uniform(-0.8, 0.8, k)], -1)
        self.yaw[idx, 0] = r.uniform(-0.5, 0.5, k)
        self.yaw[idx, 1] = np.pi + r.uniform(-0.5, 0.5, k)
        # sometimes start from a random mid-game situation instead of a kickoff
        mid = r.random(k) < 0.5
        mi = idx[mid]
        m = len(mi)
        self.pos[mi] = np.stack([r.uniform(-L + 0.4, L - 0.4, (m, 2)), r.uniform(-W + 0.4, W - 0.4, (m, 2))], -1)
        self.yaw[mi] = r.uniform(-np.pi, np.pi, (m, 2))
        self.ball[idx] = np.stack([r.uniform(-0.2, 0.2, k), r.uniform(-0.3, 0.3, k)], -1)
        self.ball[mi] = np.stack([r.uniform(-L + 0.5, L - 0.5, m), r.uniform(-W + 0.4, W - 0.4, m)], -1)
        self.bvel[idx] = 0
        self.vb[idx] = 0
        self.vs[idx] = 0
        self.cmd[idx] = 0
        self.last_act[idx] = 0
        self.steps[idx] = 0
        self.kick_gain[idx] = r.uniform(1.2, 3.5, k)
        if self.realistic:
            # rolling resistance of indoor floors to grass (realism.SURFACES), and air drag
            # 0.5 rho Cd A / m for air from 0 to 35 C
            self.ball_dec[idx] = r.uniform(0.3, 1.1, k)
            rho = r.uniform(1.10, 1.30, k)
            self.ball_drag[idx] = 0.5 * rho * BALL.drag_coef * np.pi * BALL.radius ** 2 / BALL.mass
        else:
            self.ball_dec[idx] = r.uniform(0.08, 0.35, k)
        self.tau[idx] = r.uniform(0.08, 0.2, k)
        self.score[idx] = 0
        self._snapshot(idx)
        self.track.reset(idx, self.ball[idx][:, None, :])

    # ---- observations ---------------------------------------------------
    def _snapshot(self, idx=slice(None)):
        """What the cameras see now; the players act on it one step (0.1 s) later."""
        self.seen_pos[idx] = self.pos[idx]
        self.seen_yaw[idx] = self.yaw[idx]
        self.seen_vel[idx] = to_world(self.vb[idx, :, :2], self.yaw[idx])
        self.seen_ball[idx] = self.ball[idx]
        self.seen_bvel[idx] = self.bvel[idx]

    def observe(self, side):
        """Egocentric observation for robot `side` (0 or 1) in every env, mirrored so that
        every robot attacks towards +x. With realism, the ball and the opponent come from the
        cameras 0.1 s ago with detection noise, and the robot's own pose has localisation noise."""
        n = self.n
        me, op = side, 1 - side
        sgn = 1.0 if side == 0 else -1.0
        if self.realistic:
            g = self.rng.normal
            own = self.pos[:, me] + g(0, NOISE.self_pos, (n, 2))
            yme = self.yaw[:, me] + g(0, NOISE.self_yaw, n)
            opp = self.seen_pos[:, op] + g(0, NOISE.opp_pos, (n, 2))
            yop = self.seen_yaw[:, op] + g(0, NOISE.opp_yaw, n)
            vo_w = self.seen_vel[:, op] + g(0, NOISE.ball_vel, (n, 2))
            ball, bvel = self.track.pos[:, me], self.track.vel[:, me]
        else:
            own, yme, opp, yop = self.pos[:, me], self.yaw[:, me], self.pos[:, op], self.yaw[:, op]
            vo_w = to_world(self.vb[:, op, :2], self.yaw[:, op])
            ball, bvel = self.ball, self.bvel
        p = own * sgn
        po = opp * sgn
        b = ball * sgn
        bv = bvel * sgn
        yaw = yme + (0 if side == 0 else np.pi)
        yo = yop + (0 if side == 0 else np.pi)
        vo_world = vo_w * sgn
        goal = np.array([L, 0.0])
        own = np.array([-L, 0.0])
        rel = lambda v: to_body(v - p, yaw)
        obs = np.concatenate([
            p / np.array([L, W]), np.sin(yaw)[:, None], np.cos(yaw)[:, None],
            self.vb[:, me],
            rel(b), to_body(bv, yaw), b / np.array([L, W]),
            rel(po), np.sin(yo - yaw)[:, None], np.cos(yo - yaw)[:, None], to_body(vo_world, yaw),
            rel(np.broadcast_to(goal, (n, 2))), rel(np.broadcast_to(own, (n, 2))),
            self.kind[:, me:me + 1].astype(float), self.kind[:, op:op + 1].astype(float),
            self.last_act[:, me],
            self.track.features()[:, me] if self.realistic else np.tile([1.0, 0.0], (n, 1)),
        ], 1)
        return obs.astype(np.float32)

    def update_vision(self):
        """Each robot's camera looks at the 0.1 s old snapshot: can it see the ball?"""
        for s in (0, 1):
            o = 1 - s
            vis, dist = ball_visible(self.seen_pos[:, s], self.seen_yaw[:, s], self.seen_ball,
                                     self.seen_pos[:, o], np.array(VISION.body_r)[self.kind[:, o]],
                                     np.array(VISION.blind)[self.kind[:, s]], self.rng)
            self.track.update(vis, dist, self.seen_ball, self.seen_bvel, self.dt, self.ball_dec, side=s)

    # ---- dynamics -------------------------------------------------------
    def _command(self, act, side):
        a = np.clip(act, -1, 1)
        kind = self.kind[:, side]
        vx = np.where(a[:, 0] > 0, a[:, 0] * MAX_FWD[kind], a[:, 0] * MAX_BACK)
        return np.stack([vx, a[:, 1] * MAX_SIDE, a[:, 2] * MAX_YAW], -1)

    def step(self, act0, act1):
        n, h = self.n, self.dt / self.substeps
        self.cmd[:, 0] = self._command(act0, 0)
        self.cmd[:, 1] = self._command(act1, 1)
        self.last_act[:, 0] = np.clip(act0, -1, 1)
        self.last_act[:, 1] = np.clip(act1, -1, 1)
        bx_old = self.ball[:, 0].copy()
        d_old = np.linalg.norm(self.ball[:, None] - self.pos, axis=-1)
        bump = np.zeros(n)
        goal = np.zeros(n, dtype=int)      # +1 home (side 0) scored, -1 away scored
        for _ in range(self.substeps):
            lim = np.array([2.0, 2.0, 6.0]) * h
            self.vs += np.clip(self.cmd - self.vs, -lim, lim)
            self.vb += (self.vs - self.vb) * (h / self.tau)[:, None, None]
            vw = to_world(self.vb[..., :2], self.yaw)
            self.pos += vw * h
            self.yaw += self.vb[..., 2] * h
            self.pos[..., 0] = np.clip(self.pos[..., 0], -L + 0.25, L - 0.25)
            self.pos[..., 1] = np.clip(self.pos[..., 1], -W + 0.2, W - 0.2)
            # robot-robot contact
            dvec = self.pos[:, 0] - self.pos[:, 1]
            dist = np.linalg.norm(dvec, axis=-1) + 1e-6
            rsum = BODY_R[self.kind[:, 0]] + BODY_R[self.kind[:, 1]]
            over = np.clip(rsum - dist, 0, None)
            push = (dvec / dist[:, None]) * (over / 2)[:, None]
            self.pos[:, 0] += push
            self.pos[:, 1] -= push
            bump += over > 0
            # ball rolling
            self.ball += self.bvel * h
            sp = np.linalg.norm(self.bvel, axis=-1) + 1e-9
            dec = self.ball_dec + self.ball_drag * sp ** 2
            self.bvel *= (np.clip(sp - dec * h, 0, None) / sp)[:, None]
            # ball-robot contacts
            for s in (0, 1):
                discs = DISCS[self.kind[:, s]]                         # (n, 5, 3)
                off = to_world(discs[..., :2], self.yaw[:, s, None])   # (n, 5, 2)
                c = self.pos[:, s, None] + off
                wz = self.vb[:, s, 2][:, None]
                vd = vw[:, s, None] + np.stack([-wz * off[..., 1], wz * off[..., 0]], -1)
                diff = self.ball[:, None] - c
                dd = np.linalg.norm(diff, axis=-1) + 1e-9
                hit = dd < RB + discs[..., 2]
                if not hit.any():
                    continue
                # use the deepest contact per env
                pen = np.where(hit, RB + discs[..., 2] - dd, -1)
                j = pen.argmax(1)
                e = np.nonzero(hit.any(1))[0]
                jj = j[e]
                nrm = diff[e, jj] / dd[e, jj, None]
                self.ball[e] = c[e, jj] + nrm * (RB + discs[e, jj, 2])[:, None]
                vn_b = np.sum(self.bvel[e] * nrm, -1)
                vn_d = np.sum(vd[e, jj] * nrm, -1)
                target = np.where(vn_d > 0, self.kick_gain[e] * vn_d, -0.3 * vn_b)
                dv = np.clip(target - vn_b, 0, None)
                self.bvel[e] += dv[:, None] * nrm
            # walls and goals
            yb = np.abs(self.ball[:, 1]) > W - RB
            self.bvel[yb, 1] *= -0.6
            self.ball[:, 1] = np.clip(self.ball[:, 1], -W + RB, W - RB)
            in_mouth = np.abs(self.ball[:, 1]) < G - RB * 0.5
            xb = (np.abs(self.ball[:, 0]) > L - RB) & ~in_mouth
            self.bvel[xb, 0] *= -0.6
            self.ball[xb, 0] = np.clip(self.ball[xb, 0], -L + RB, L - RB)
            scored = (np.abs(self.ball[:, 0]) > L + RB) & in_mouth & (goal == 0)
            goal[scored] = np.where(self.ball[scored, 0] > 0, 1, -1)
            self.ball[:, 0] = np.clip(self.ball[:, 0], -L - 0.5, L + 0.5)

        self._snapshot()
        if self.realistic:
            self.update_vision()
        self.steps += 1
        d_new = np.linalg.norm(self.ball[:, None] - self.pos, axis=-1)
        rew = np.zeros((n, 2))
        for s, sgn in ((0, 1.0), (1, -1.0)):
            rew[:, s] = (10.0 * goal * sgn
                         + 1.0 * (self.ball[:, 0] - bx_old) * sgn
                         + 0.5 * np.where(d_old[:, s] > 0.5, d_old[:, s] - d_new[:, s], 0.0)
                         - 0.2 * bump)
        self.score[:, 0] += goal == 1
        self.score[:, 1] += goal == -1
        timeout = self.steps >= self.max_steps
        done = (goal != 0) | timeout
        info = {"goal": goal.copy(), "timeout": timeout & (goal == 0), "bump": bump}
        return rew, done, info


# the hand-written player's top speed in the match: 0.9 x the walker's command range
SCRIPTED_FWD = np.array([1.5, 1.8]) * 0.9
AVOID_RADIUS, AVOID_GAIN = 1.0, 3.5


def scripted_actions(env: Soccer2D, side, mode, opp_dribbling=None):
    """Vectorised version of the hand-written Player (player.py), returning normalised actions.
    `mode` is a bool array (dribbling or not) kept by the caller; `opp_dribbling` says whether
    the other robot is dribbling (it then has right of way)."""
    n = env.n
    sgn = 1.0 if side == 0 else -1.0
    p = env.pos[:, side] * sgn
    yaw = env.yaw[:, side] + (0 if side == 0 else np.pi)
    if getattr(env, "realistic", False):     # the same limited camera view as the learner
        ball, bvel = env.track.pos[:, side], env.track.vel[:, side]
    else:
        ball, bvel = env.ball, env.bvel
    b = ball * sgn + 0.35 * bvel * sgn
    b[:, 0] = np.clip(b[:, 0], -L + 0.15, L - 0.15)
    b[:, 1] = np.clip(b[:, 1], -W + 0.15, W - 0.15)
    kind = env.kind[:, side]
    nose = np.where(kind == 0, 0.33, 0.42)
    goal = np.array([L + 0.3, 0.0])
    u = goal - b
    u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-9
    perp = np.stack([-u[:, 1], u[:, 0]], -1)
    rel = p - b
    along = np.sum(rel * u, -1)
    sidev = np.sum(rel * perp, -1)
    stand = RB + nose + 0.05
    head_err = np.arctan2(u[:, 1], u[:, 0]) - yaw
    head_err = (head_err + np.pi) % (2 * np.pi) - np.pi
    aligned = (along < -0.05) & (np.abs(sidev) < 0.18) & (np.abs(head_err) < 0.45)
    lose = (along > 0.0) | (np.abs(sidev) > 0.35) | (along < -(stand + 0.6))
    mode[:] = np.where(mode, ~lose, aligned & (along > -(stand + 0.35)))
    maxv = SCRIPTED_FWD[kind]
    behind = b - u * (stand + 0.15)[:, None]
    around = (along > -stand * 0.6) & (np.abs(sidev) < stand + 0.25)
    s = np.where(sidev >= 0, 1.0, -1.0)
    circ = b + perp * (s * (stand + 0.35))[:, None] - u * 0.25
    tgt = np.where(around[:, None], circ, behind)
    tgt = np.where(mode[:, None], b + u * 0.8, tgt)
    to_t = tgt - p
    dist = np.linalg.norm(to_t, axis=-1) + 1e-9
    to_b = b - p
    face = np.where(mode[:, None], u, np.where((dist > 0.9)[:, None], to_t, to_b))
    speed = np.where(mode, maxv, np.clip(1.4 * dist, 0, maxv))
    vw = to_t / dist[:, None] * np.minimum(speed, 3 * dist)[:, None]
    # keep a safe distance from the other robot, unless dribbling with right of way
    opp_seen = getattr(env, "opp_pos", None)       # where this robot sees the other one
    opp = (opp_seen[:, side] if opp_seen is not None else env.pos[:, 1 - side]) * sgn
    away = p - opp
    gap = np.linalg.norm(away, axis=-1) + 1e-9
    ua = away / gap[:, None]
    has_way = mode & ~(np.zeros(n, bool) if opp_dribbling is None else opp_dribbling)
    near = (gap < AVOID_RADIUS) & ~has_way
    towards = np.minimum(0.0, np.sum(vw * ua, -1))
    vw = np.where(near[:, None], vw - towards[:, None] * ua
                  + ua * (AVOID_GAIN * (AVOID_RADIUS - gap))[:, None], vw)
    herr = np.arctan2(face[:, 1], face[:, 0]) - yaw
    herr = (herr + np.pi) % (2 * np.pi) - np.pi
    vw *= np.clip(1.2 - np.abs(herr) / 1.5, 0.3, 1.0)[:, None]
    vb = to_body(vw, yaw)
    vx = np.where(vb[:, 0] > 0, vb[:, 0] / MAX_FWD[kind], vb[:, 0] / MAX_BACK)
    act = np.stack([vx, vb[:, 1] / MAX_SIDE, 3.0 * herr / MAX_YAW], -1).clip(-1, 1)
    if getattr(env, "realistic", False):
        # lost the ball for over a second: stop and turn to look for it
        lost = env.track.since[:, side] > 1.0
        act[lost] = [0.0, 0.0, 0.6]
    return act

