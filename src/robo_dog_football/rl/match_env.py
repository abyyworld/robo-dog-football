"""Batched full-physics match: hundreds of Go2 vs A2 matches stepped in parallel C threads.

Both robots walk with their trained RL walking policies (PD position actuators inside the
physics, like walking training). The football players act at 10 Hz on top, through the same
(vx, vy, wz) interface as in the normal match. Used to fine-tune and evaluate the player.
"""

import mujoco
import numpy as np
from mujoco import rollout

from .. import realism, scene
from ..gait import CONFIGS as GAIT
from ..realism import (BACKLASH, ENCODER_BIAS, GYRO_BIAS, LOCALISATION, LOOK_AFTER, LOOK_YAW_RATE, NOISE,
                       RECOVERY_TIME,
                       STUCK_RADIUS, STUCK_TIME, VISION, BallTracker,
                       Conditions, ball_visible)
from ..rl_walker import POLICY_DIR
from .reference import reference_q
from .soccer2d import MAX_BACK, MAX_FWD, MAX_SIDE, MAX_YAW, to_body, to_world
from .walk_env import BASE, LEG_ORDER, WALK_CONFIGS, quat_rotate_inv

L, W, G, RB = scene.HALF_LENGTH, scene.HALF_WIDTH, scene.GOAL_HALF_WIDTH, scene.BALL_RADIUS
KINDS = ("go2", "a2")          # home, away
KIND_ID = {"go2": 0, "a2": 1}


class BatchMLP:
    """Numpy MLP (ELU) for a batch of observations, from an exported .npz."""

    def __init__(self, path):
        z = np.load(path)
        self.mean, self.std = z["obs_mean"], np.sqrt(z["obs_var"] + 1e-8)
        n = len([k for k in z.files if k.startswith("w")])
        self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]

    def __call__(self, x):
        x = x[..., :len(self.mean)]       # older players were trained without the last inputs
        x = np.clip((x - self.mean) / self.std, -5, 5)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


class MatchEnv:
    player_dt = 0.1

    def __init__(self, n=256, nthread=8, seed=0, realistic=True, nvariants=8):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.realistic = realistic
        gains = {k: (WALK_CONFIGS[k].kp, WALK_CONFIGS[k].kd) for k in KINDS}
        self.wc = [WALK_CONFIGS[k] for k in KINDS]
        sim_dt = self.wc[0].sim_dt
        self.m = m = scene.build(*KINDS, pd_gains=gains, timestep=sim_dt)
        # weather, pitch surface, wind and battery charge differ between matches
        self.conds = [Conditions()] + [realism.random_conditions(self.rng) for _ in range(nvariants - 1)]
        variants = [m] + [scene.build(*KINDS, pd_gains=gains, timestep=sim_dt, cond=c) for c in self.conds[1:]]
        if not realistic:
            variants = [m]
        self.sim_dt = sim_dt
        self.sub = self.wc[0].decimation                      # physics steps per walker step
        self.wsteps = int(round(self.player_dt / (sim_dt * self.sub)))  # walker steps per player step
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self.roll = rollout.Rollout(nthread=nthread)
        self.models = [variants[i % len(variants)] for i in range(n)]
        self.nstate = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        assert self.nstate == 1 + m.nq + m.nv + m.na
        self.qo, self.vo, self.ao = 1, 1 + m.nq, 1 + m.nq + m.nv
        self.delay = np.zeros((n, 2), dtype=int)
        self.track = BallTracker((n, 2), self.rng)     # each robot's belief about the ball
        self.down = np.zeros((n, 2))                     # seconds left of a fall recovery
        self.enc_bias = np.zeros((n, 2, 12))
        self.gyro_bias = np.zeros((n, 2, 3))
        self.walkers = [BatchMLP(POLICY_DIR / f"{k}_walk.npz") for k in KINDS]
        self.free_q, self.free_v, self.jq, self.jv, self.act = [], [], [], [], []
        for prefix, kind in zip(("home/", "away/"), KINDS):
            bid = m.body(f"{prefix}{BASE[kind]}").id
            jid = m.body_jntadr[bid]
            self.free_q.append(m.jnt_qposadr[jid])
            self.free_v.append(m.jnt_dofadr[jid])
            joints = [m.joint(f"{prefix}{l}_{p}_joint").id for l in LEG_ORDER for p in ("hip", "thigh", "calf")]
            self.jq.append(np.array([m.jnt_qposadr[j] for j in joints]))
            self.jv.append(np.array([m.jnt_dofadr[j] for j in joints]))
            self.act.append(np.array([m.actuator(f"{prefix}{l}_{p}").id for l in LEG_ORDER
                                      for p in ("hip", "thigh", "calf")]))
        self.ball_q = m.jnt_qposadr[m.joint("ball").id]
        self.ball_v = m.jnt_dofadr[m.joint("ball").id]
        self.default = [np.tile(np.array(w.default), 4) for w in self.wc]
        self.period = [GAIT[k].period for k in KINDS]

        d = mujoco.MjData(m)
        for r, w in enumerate(self.wc):
            d.qpos[self.free_q[r] + 2] = w.base_height + 0.02
            d.qpos[self.free_q[r] + 3] = 1
            d.qpos[self.jq[r]] = self.default[r]
        mujoco.mj_forward(m, d)
        self.state0 = np.zeros(self.nstate)
        mujoco.mj_getState(m, d, self.state0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.tile(self.state0, (n, 1))
        self.st_out = np.zeros((n, self.sub, self.nstate))
        self.ctrl = np.zeros((n, self.sub, m.nu))
        self.cmd = np.zeros((n, 2, 3))        # player command (target)
        self.cmd_s = np.zeros((n, 2, 3))      # slew-limited command the walker follows
        self.wact = np.zeros((n, 2, 12))      # walker last action
        self.wact2 = np.zeros((n, 2, 12))     # and the one before (control delay)
        self.phase = np.zeros((n, 2))
        self.last_pact = np.zeros((n, 2, 3))  # player last action
        self.steps = np.zeros(n, dtype=int)
        self.kind = np.tile(np.array([0, 1]), (n, 1))
        self.falls = np.zeros(n)
        self.max_steps = 300
        self.reset(np.arange(n))

    # ---- state access ---------------------------------------------------
    def _q(self, r, i0, i1, idx=slice(None)):
        return self.state[idx, self.qo + self.free_q[r] + i0:self.qo + self.free_q[r] + i1]

    def robot_xy_yaw(self):
        pos = np.zeros((self.n, 2, 2))
        yaw = np.zeros((self.n, 2))
        for r in range(2):
            q = self.state[:, self.qo + self.free_q[r]:self.qo + self.free_q[r] + 7]
            pos[:, r] = q[:, :2]
            w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
            yaw[:, r] = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return pos, yaw

    def robot_vel(self, yaw):
        """(n, 2, 3): velocity in each robot's yaw frame (vx, vy) and yaw rate."""
        out = np.zeros((self.n, 2, 3))
        for r in range(2):
            v = self.state[:, self.vo + self.free_v[r]:self.vo + self.free_v[r] + 6]
            out[:, r, :2] = to_body(v[:, :2], yaw[:, r])
            out[:, r, 2] = v[:, 5]
        return out

    def ball(self):
        b = self.state[:, self.qo + self.ball_q:self.qo + self.ball_q + 3]
        bv = self.state[:, self.vo + self.ball_v:self.vo + self.ball_v + 3]
        return b, bv

    # ---- resets ---------------------------------------------------------
    def _place_robot(self, idx, r, x, y, yaw):
        s = self.state
        qo = self.qo + self.free_q[r]
        s[idx, qo:qo + 2] = np.stack([x, y], -1)
        s[idx, qo + 2] = self.wc[r].base_height + 0.02
        s[idx, qo + 3] = np.cos(yaw / 2)
        s[idx, qo + 4:qo + 6] = 0
        s[idx, qo + 6] = np.sin(yaw / 2)
        vo = self.vo + self.free_v[r]
        s[idx, vo:vo + 6] = 0
        s[np.ix_(idx, self.qo + self.jq[r])] = self.default[r]
        s[np.ix_(idx, self.vo + self.jv[r])] = 0
        self.cmd[idx, r] = 0
        self.cmd_s[idx, r] = 0
        self.wact[idx, r] = 0
        self.wact2[idx, r] = 0

    def place_ball(self, idx, x, y):
        s = self.state
        bq = self.qo + self.ball_q
        s[idx, bq:bq + 3] = np.stack([x, y, np.full_like(x, RB)], -1)
        s[idx, bq + 3:bq + 7] = [1, 0, 0, 0]
        s[idx, self.vo + self.ball_v:self.vo + self.ball_v + 6] = 0

    def reset(self, idx):
        k = len(idx)
        if k == 0:
            return
        r = self.rng
        self.state[idx] = self.state0
        x0 = r.uniform(-0.6, -0.3, k) * L
        x1 = r.uniform(0.3, 0.6, k) * L
        y0, y1 = r.uniform(-0.8, 0.8, k), r.uniform(-0.8, 0.8, k)
        yaw0 = r.uniform(-0.5, 0.5, k)
        yaw1 = np.pi + r.uniform(-0.5, 0.5, k)
        bx, by = r.uniform(-0.2, 0.2, k), r.uniform(-0.3, 0.3, k)
        mid = r.random(k) < 0.5          # half the episodes start mid-game
        m_ = mid.sum()
        x0[mid], x1[mid] = r.uniform(-L + 0.5, L - 0.5, m_), r.uniform(-L + 0.5, L - 0.5, m_)
        y0[mid], y1[mid] = r.uniform(-W + 0.5, W - 0.5, m_), r.uniform(-W + 0.5, W - 0.5, m_)
        yaw0[mid], yaw1[mid] = r.uniform(-np.pi, np.pi, m_), r.uniform(-np.pi, np.pi, m_)
        bx[mid], by[mid] = r.uniform(-L + 0.6, L - 0.6, m_), r.uniform(-W + 0.5, W - 0.5, m_)
        # keep robots apart from each other at the start
        close = np.hypot(x0 - x1, y0 - y1) < 1.0
        x1[close] = np.clip(x0[close] + 1.2, -L + 0.5, L - 0.5)
        self._place_robot(idx, 0, x0, y0, yaw0)
        self._place_robot(idx, 1, x1, y1, yaw1)
        self.place_ball(idx, bx, by)
        self.phase[idx] = r.random((k, 2))
        if self.realistic:
            self.state[np.ix_(idx, np.arange(self.ao, self.nstate))] = r.uniform(0, 30, (k, self.m.na))
            self.delay[idx] = r.integers(1, 9, (k, 2))
            self.enc_bias[idx] = r.uniform(-ENCODER_BIAS, ENCODER_BIAS, (k, 2, 12))
            self.gyro_bias[idx] = r.uniform(-GYRO_BIAS, GYRO_BIAS, (k, 2, 3))
        self._snapshot(idx)
        self.track.reset(idx, self.ball()[0][idx, None, :2])
        if not hasattr(self, "loc_err"):
            self.loc_err = np.zeros((self.n, 2, 3))     # each robot's own pose error (x, y, yaw)
            self.lost_off = np.zeros((self.n, 2, 3))
            self.lost_t = np.zeros((self.n, 2))
        # just placed for kickoff: it takes a moment to find itself
        k = len(idx)
        self.lost_t[idx] = self.rng.uniform(0.5, 1.5, (k, 2)) * LOCALISATION.settle_time
        self.lost_off[idx] = self._lost_offsets((k, 2))
        if not hasattr(self, "stuck_t"):
            self.stuck_t = np.zeros(self.n)
            self.stuck_anchor = np.zeros((self.n, 2))
        self.stuck_t[idx] = 0.0
        self.stuck_anchor[idx] = self.ball()[0][idx, :2]
        self.down[idx] = 0
        self.last_pact[idx] = 0
        self.steps[idx] = 0
        self.falls[idx] = 0

    # ---- self-localisation (fast model of localization.py) ------------------
    def _lost_offsets(self, shape):
        r = self.rng
        ang = r.uniform(-np.pi, np.pi, shape)
        d = r.uniform(0.5, 2.0, shape)
        return np.stack([d * np.cos(ang), d * np.sin(ang), r.normal(0, 0.8, shape)], -1)

    def _update_localisation(self, dt):
        n = self.n
        loc = LOCALISATION
        kind = self.kind
        sd = np.stack([np.array(loc.pos_sd)[kind], np.array(loc.pos_sd)[kind], np.array(loc.yaw_sd)[kind]], -1)
        self.loc_err = self.rng.normal(0, 1, (n, 2, 3)) * sd
        start = (self.lost_t <= 0) & (self.rng.random((n, 2)) < np.array(loc.lost_rate)[kind] / 60 * dt)
        if start.any():
            self.lost_t[start] = self.rng.exponential(np.array(loc.lost_time)[kind][start])
            self.lost_off[start] = self._lost_offsets(start.sum())
        lost = self.lost_t > 0
        self.loc_err[lost] += self.lost_off[lost]
        self.lost_t = np.maximum(self.lost_t - dt, 0.0)

    def _belief(self, s, p_world, v_world=None):
        """A measurement relative to robot s (camera, lidar), in the frame robot s believes in."""
        pos, _ = self.robot_xy_yaw()
        e = self.loc_err[:, s]
        own = pos[:, s]
        p = own + e[:, :2] + to_world(p_world - own, e[:, 2])
        if v_world is None:
            return p
        return p, to_world(v_world, e[:, 2])

    # ---- observations ---------------------------------------------------
    def _snapshot(self, idx=slice(None)):
        """What the cameras see now; players act on it one player step (0.1 s) later."""
        if not hasattr(self, "seen_pos"):
            self.seen_pos = np.zeros((self.n, 2, 2))
            self.seen_yaw = np.zeros((self.n, 2))
            self.seen_vel = np.zeros((self.n, 2, 2))
            self.seen_ball = np.zeros((self.n, 2))
            self.seen_bvel = np.zeros((self.n, 2))
        pos, yaw = self.robot_xy_yaw()
        vel = self.robot_vel(yaw)
        b, bv = self.ball()
        self.seen_pos[idx] = pos[idx]
        self.seen_yaw[idx] = yaw[idx]
        for r in range(2):
            self.seen_vel[idx, r] = to_world(vel[:, r, :2], yaw[:, r])[idx]
        self.seen_ball[idx] = b[idx, :2]
        self.seen_bvel[idx] = bv[idx, :2]

    def player_obs(self, side):
        n = self.n
        me, op = side, 1 - side
        sgn = 1.0 if side == 0 else -1.0
        pos, yaw = self.robot_xy_yaw()
        vel = self.robot_vel(yaw)
        if self.realistic:
            g = self.rng.normal
            loc = LOCALISATION
            vk = self.kind[:, me]
            e = self.loc_err[:, me]
            own = pos[:, me] + e[:, :2]
            yme = yaw[:, me] + e[:, 2]
            po_w, vo_w = self._belief(me, self.seen_pos[:, op], self.seen_vel[:, op])
            po_w = po_w + g(0, 1, (n, 2)) * np.array(loc.opp_sd)[vk][:, None]
            yop = self.seen_yaw[:, op] + e[:, 2] + g(0, 1, n) * np.array(loc.opp_yaw_sd)[vk]
            vo_w = vo_w + g(0, 1, (n, 2)) * np.array(loc.opp_vel_sd)[vk][:, None]
            b, bv = self.track.pos[:, me], self.track.vel[:, me]
        else:
            own, yme, po_w, yop = pos[:, me], yaw[:, me], pos[:, op], yaw[:, op]
            vo_w = to_world(vel[:, op, :2], yaw[:, op])
            b, bv = self.ball()
            b, bv = b[:, :2], bv[:, :2]
        p, po = own * sgn, po_w * sgn
        ym = yme + (0 if side == 0 else np.pi)
        yo = yop + (0 if side == 0 else np.pi)
        vo_world = vo_w * sgn
        bb, bbv = b * sgn, bv * sgn

        def rel(q):
            return to_body(q - p, ym)

        goal = np.broadcast_to(np.array([L, 0.0]), (n, 2))
        own = np.broadcast_to(np.array([-L, 0.0]), (n, 2))
        return np.concatenate([
            p / np.array([L, W]), np.sin(ym)[:, None], np.cos(ym)[:, None], vel[:, me],
            rel(bb), to_body(bbv, ym), bb / np.array([L, W]),
            rel(po), np.sin(yo - ym)[:, None], np.cos(yo - ym)[:, None], to_body(vo_world, ym),
            rel(goal), rel(own),
            self.kind[:, me:me + 1].astype(float), self.kind[:, op:op + 1].astype(float),
            self.last_pact[:, me],
            self.track.features()[:, me] if self.realistic else np.tile([1.0, 0.0], (n, 1)),
        ], 1).astype(np.float32)

    def as_soccer2d(self):
        """A light view with the fields scripted_actions() reads."""
        class View:
            pass
        v = View()
        v.n = self.n
        v.pos, v.yaw = self.robot_xy_yaw()
        b, bv = self.ball()
        v.ball, v.bvel = b[:, :2].copy(), bv[:, :2].copy()
        if self.realistic:      # the hand-written player sees through the same cameras
            g = self.rng.normal
            # each robot's own belief: its position and heading, and where it sees the other
            v.pos, v.yaw = v.pos.copy() + self.loc_err[:, :, :2], v.yaw + self.loc_err[:, :, 2]
            loc = LOCALISATION
            v.opp_pos = np.zeros_like(v.pos)
            for s in (0, 1):
                v.opp_pos[:, s] = (self._belief(s, self.seen_pos[:, 1 - s])
                                   + g(0, 1, (self.n, 2)) * np.array(loc.opp_sd)[self.kind[:, s]][:, None])
            v.realistic, v.track = True, self.track
        v.kind = self.kind
        return v

    def _walker_obs(self, r):
        s = self.state
        qo, vo = self.qo + self.free_q[r], self.vo + self.free_v[r]
        quat = s[:, qo + 3:qo + 7]
        grav = quat_rotate_inv(quat, np.tile([0, 0, -1.0], (self.n, 1)))
        ang = s[:, vo + 3:vo + 6]
        jq, jv = s[:, self.qo + self.jq[r]], s[:, self.vo + self.jv[r]]
        if self.realistic:
            u = lambda *sh: self.rng.uniform(-1, 1, sh)
            ang = ang + NOISE.ang_vel * u(self.n, 3) + self.gyro_bias[:, r]
            grav = grav + NOISE.gravity * u(self.n, 3)
            # backlash: load direction from the PD error of the last command
            load = np.sign(self.ctrl[:, -1, self.act[r]] - s[:, self.qo + self.jq[r]])
            jq = jq + NOISE.joint_pos * u(self.n, 12) + self.enc_bias[:, r] - 0.5 * BACKLASH * load
            jv = jv + NOISE.joint_vel * u(self.n, 12)
        ph = 2 * np.pi * self.phase[:, r]
        return np.concatenate([
            ang * 0.25, grav, self.cmd_s[:, r] * np.array([2.0, 2.0, 0.25]),
            jq - self.default[r], jv * 0.05,
            self.wact[:, r], np.sin(ph)[:, None], np.cos(ph)[:, None],
        ], 1)

    # ---- stepping -------------------------------------------------------
    def _to_cmd(self, act, r):
        a = np.clip(act, -1, 1)
        vx = np.where(a[:, 0] > 0, a[:, 0] * MAX_FWD[r], a[:, 0] * MAX_BACK)
        return np.stack([vx, a[:, 1] * MAX_SIDE, a[:, 2] * MAX_YAW], -1)

    def step(self, act0, act1):
        """One player step (0.1 s). Returns rewards (n, 2), done (n,), info."""
        n = self.n
        self.cmd[:, 0] = self._to_cmd(act0, 0)
        self.cmd[:, 1] = self._to_cmd(act1, 1)
        if self.realistic:
            # lost the ball for too long: turn on the spot to find it (as in the match)
            lost = self.track.since > LOOK_AFTER["rl"]
            self.cmd[lost] = [0.0, 0.0, LOOK_YAW_RATE]
        self.last_pact[:, 0] = np.clip(act0, -1, 1)
        self.last_pact[:, 1] = np.clip(act1, -1, 1)
        b_old = self.ball()[0][:, 0].copy()
        pos, _ = self.robot_xy_yaw()
        d_old = np.linalg.norm(self.ball()[0][:, None, :2] - pos, axis=-1)
        bump = np.zeros(n)
        goal = np.zeros(n, dtype=int)
        fell = np.zeros((n, 2), dtype=bool)
        wdt = self.sim_dt * self.sub
        for _ in range(self.wsteps):
            for r in range(2):
                # a robot getting up after a fall stands still
                tgt = np.where((self.down[:, r] > 0)[:, None], 0.0, self.cmd[:, r])
                dv = np.clip(tgt - self.cmd_s[:, r], -2.0 * wdt, 2.0 * wdt)
                dv[:, 2] = np.clip(tgt[:, 2] - self.cmd_s[:, r, 2], -6 * wdt, 6 * wdt)
                self.cmd_s[:, r] += dv
                a = np.clip(self.walkers[r](self._walker_obs(r)), -5, 5)
                prev, prev2 = self.wact[:, r].copy(), self.wact2[:, r].copy()
                self.wact2[:, r] = prev
                self.wact[:, r] = a
                d = self.delay[:, r][:, None]
                for k in range(self.sub):
                    ph = (self.phase[:, r] + (k + 1) * self.sim_dt / self.period[r]) % 1.0
                    ak = np.where(k < d - self.sub, prev2, np.where(k < d, prev, a))
                    self.ctrl[:, k, self.act[r]] = (reference_q(KINDS[r], self.cmd_s[:, r], ph)
                                                    + self.wc[r].action_scale * ak)
            self.roll.rollout(self.models, self.datas, np.ascontiguousarray(self.state), self.ctrl,
                              nstep=self.sub, skip_checks=True, state=self.st_out)
            self.state = self.st_out[:, -1].copy()
            for r in range(2):
                self.phase[:, r] = (self.phase[:, r] + wdt / self.period[r]) % 1.0
            pos, yaw = self.robot_xy_yaw()
            bump += np.linalg.norm(pos[:, 0] - pos[:, 1], axis=-1) < 0.75
            b = self.ball()[0]
            in_mouth = np.abs(b[:, 1]) < G
            scored = (np.abs(b[:, 0]) > L + RB) & in_mouth & (goal == 0)
            goal[scored] = np.where(b[scored, 0] > 0, 1, -1)
            # referee: stand fallen robots back up where they are
            for r in range(2):
                q = self.state[:, self.qo + self.free_q[r] + 3:self.qo + self.free_q[r] + 7]
                g = quat_rotate_inv(q, np.tile([0, 0, -1.0], (n, 1)))
                f = np.nonzero(g[:, 2] > -0.5)[0]
                if len(f):
                    fell[f, r] = True
                    if self.realistic:
                        self.down[f, r] = RECOVERY_TIME
                    self._place_robot(f, r, pos[f, r, 0], pos[f, r, 1], yaw[f, r])
            out = (np.abs(b[:, 1]) > W + 0.3) | (b[:, 2] > 1.5) | (np.abs(b[:, 0]) > L + 0.8)
            o = np.nonzero(out & (goal == 0))[0]
            if len(o):
                self.place_ball(o, np.zeros(len(o)), self.rng.uniform(-0.5, 0.5, len(o)))

            self.down = np.maximum(self.down - wdt, 0.0)
        self._snapshot()
        if self.realistic:
            self._update_localisation(self.player_dt)
            body_r = np.array(VISION.body_r)
            for s in (0, 1):
                o = 1 - s
                vis, dist = ball_visible(self.seen_pos[:, s], self.seen_yaw[:, s], self.seen_ball,
                                         self.seen_pos[:, o], body_r[self.kind[:, o]],
                                         np.array(VISION.blind)[self.kind[:, s]], self.rng)
                dec = np.array([c.rolling_decel for c in self.conds])[np.arange(n) % len(self.conds)]
                vis = vis & (self.rng.random(n) > 0.03)       # frames dropped on the robot's computer
                bb, bbv = self._belief(s, self.seen_ball, self.seen_bvel)
                self.track.update(vis, dist, bb, bbv, self.player_dt, dec, side=s)
        # referee: a ball that stays in one small area too long is dropped again at the centre
        b2 = self.ball()[0][:, :2]
        moved = np.linalg.norm(b2 - self.stuck_anchor, axis=-1) > STUCK_RADIUS
        self.stuck_anchor[moved] = b2[moved]
        self.stuck_t = np.where(moved, 0.0, self.stuck_t + self.player_dt)
        o = np.nonzero((self.stuck_t > STUCK_TIME) & (goal == 0))[0]
        if len(o):
            self.place_ball(o, np.zeros(len(o)), self.rng.uniform(-0.5, 0.5, len(o)))
            self.stuck_anchor[o] = self.ball()[0][o, :2]
            self.stuck_t[o] = 0.0
        self.steps += 1
        self.falls += fell.sum(1)
        b = self.ball()[0]
        pos, _ = self.robot_xy_yaw()
        d_new = np.linalg.norm(b[:, None, :2] - pos, axis=-1)
        rew = np.zeros((n, 2))
        for s, sgn in ((0, 1.0), (1, -1.0)):
            rew[:, s] = (10.0 * goal * sgn
                         + 1.0 * (b[:, 0] - b_old) * sgn
                         + 0.5 * np.where(d_old[:, s] > 0.5, d_old[:, s] - d_new[:, s], 0.0)
                         - 0.2 * bump - 2.0 * fell[:, s])
        timeout = self.steps >= self.max_steps
        done = (goal != 0) | timeout
        return rew, done, {"goal": goal, "timeout": timeout & (goal == 0), "fell": fell}
