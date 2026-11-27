"""Batched velocity-tracking environment for training a walking policy on CPU.

Physics runs in C through mujoco.rollout across threads; everything else is vectorised numpy.
The policy sees what a real robot can measure (IMU + joint encoders + command) and outputs
joint position targets that a PD loop tracks, the same as Unitree's low-level control mode.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout

from .. import realism, scene
from ..gait import CONFIGS as GAIT
from ..realism import BACKLASH, ENCODER_BIAS, GYRO_BIAS, NOISE, Conditions
from .reference import reference_q, stance_mask

LEG_ORDER = ("FL", "FR", "RL", "RR")


@dataclass
class WalkConfig:
    kind: str
    kp: float
    kd: float
    default: tuple          # (hip, thigh, calf) standing angles
    base_height: float      # target base height
    cmd_range: tuple        # ((vx lo, hi), (vy lo, hi), (wz lo, hi))
    action_scale: float = 0.2
    sim_dt: float = 0.004
    decimation: int = 5     # policy at 50 Hz
    episode_s: float = 20.0
    air_time: float = 0.25


WALK_CONFIGS = {
    "go2": WalkConfig("go2", kp=80.0, kd=2.0, default=(0.0, 0.854, -1.707), base_height=0.29,
                      cmd_range=((-0.6, 1.5), (-0.6, 0.6), (-2.5, 2.5))),
    "a2": WalkConfig("a2", kp=300.0, kd=6.0, default=(0.0, 0.756, -1.513), base_height=0.43,
                     cmd_range=((-0.6, 1.8), (-0.6, 0.6), (-2.0, 2.0)), air_time=0.3),
}

BASE = {"go2": "base", "a2": "base_link"}
CALF = {"go2": 0.213, "a2": 0.275}
FOOT_R = {"go2": 0.022, "a2": 0.032}


def build_model(kind: str, kp: float, kd: float, sim_dt: float, cond: Conditions | None = None,
                **motor_kw) -> mujoco.MjModel:
    """Robot alone on a flat floor, with real motors (DC motor model, driver PD loop),
    the pitch surface, air, and foot and torque sensors."""
    cond = cond or Conditions()
    spec = scene._robot_spec(kind)
    spec.option.timestep = sim_dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    realism.set_world(spec, cond)
    # bumpy ground over a 16 m x 16 m area (flat beyond); bumps scaled for training
    realism.add_ground(spec, cond, half=(8.0, 8.0), res=0.08)
    scene.prepare_robot(spec, kind, cond, "pd", (kp, kd), **motor_kw)
    for leg in LEG_ORDER:
        calf = spec.body(f"{leg}_calf")
        calf.add_site(name=f"{leg}_foot", pos=[0, 0, -CALF[kind]], size=[FOOT_R[kind] + 0.008, 0, 0])
    for leg in LEG_ORDER:
        spec.add_sensor(name=f"{leg}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{leg}_foot")
    for leg in LEG_ORDER:
        spec.add_sensor(name=f"{leg}_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{leg}_foot")
    for leg in LEG_ORDER:
        spec.add_sensor(name=f"{leg}_vel", type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{leg}_foot")
    for leg in LEG_ORDER:
        for part in ("hip", "thigh", "calf"):
            spec.add_sensor(name=f"{leg}_{part}_tau", type=mujoco.mjtSensor.mjSENS_ACTUATORFRC,
                            objtype=mujoco.mjtObj.mjOBJ_ACTUATOR, objname=f"{leg}_{part}")
    return spec.compile()


def quat_rotate_inv(q, v):
    """Rotate world vectors v into the body frame given body quaternions q (w, x, y, z)."""
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    u = np.concatenate([-x, -y, -z], 1)
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class WalkEnv:
    obs_dim = 47
    act_dim = 12

    def __init__(self, kind="go2", num_envs=1024, nthread=10, seed=0, realistic=True):
        self.cfg = c = WALK_CONFIGS[kind]
        self.kind, self.n = kind, num_envs
        self.rng = np.random.default_rng(seed)
        self.m = build_model(kind, c.kp, c.kd, c.sim_dt)
        m = self.m
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self.roll = rollout.Rollout(nthread=nthread)
        self.nstate = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        assert self.nstate == 1 + m.nq + m.nv + m.na, "unexpected state layout"
        self.qo, self.vo, self.ao = 1, 1 + m.nq, 1 + m.nq + m.nv
        self.realistic = realistic
        # joint/actuator index maps in policy order (FL, FR, RL, RR) x (hip, thigh, calf)
        self.jq = np.array([m.jnt_qposadr[m.joint(f"{l}_{p}_joint").id]
                            for l in LEG_ORDER for p in ("hip", "thigh", "calf")])
        self.jv = np.array([m.jnt_dofadr[m.joint(f"{l}_{p}_joint").id]
                            for l in LEG_ORDER for p in ("hip", "thigh", "calf")])
        self.act_idx = np.array([m.actuator(f"{l}_{p}").id
                                 for l in LEG_ORDER for p in ("hip", "thigh", "calf")])
        self.default = np.tile(np.array(c.default), 4)
        self.tau_lim = m.actuator_forcerange[self.act_idx, 1]
        self.tau_sens = np.array([m.sensor_adr[m.sensor(f"{l}_{p}_tau").id]
                                  for l in LEG_ORDER for p in ("hip", "thigh", "calf")])
        self.jnt_lo = m.jnt_range[[m.joint(f"{l}_{p}_joint").id for l in LEG_ORDER
                                   for p in ("hip", "thigh", "calf")], 0]
        self.jnt_hi = m.jnt_range[[m.joint(f"{l}_{p}_joint").id for l in LEG_ORDER
                                   for p in ("hip", "thigh", "calf")], 1]
        self.max_steps = int(c.episode_s / (c.sim_dt * c.decimation))
        self.dt = c.sim_dt * c.decimation

        d = mujoco.MjData(m)
        d.qpos[2] = c.base_height + 0.03
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[self.jq] = self.default
        mujoco.mj_forward(m, d)
        self.state0 = np.zeros(self.nstate)
        mujoco.mj_getState(m, d, self.state0, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        n = num_envs
        # domain randomisation: a pool of model variants. Each has its own weather, pitch
        # surface and battery charge (so motor top speed), motor strength and constant, PD
        # gains, payload, joint friction, damping and rotor inertia.
        self.variants = []
        base_id = m.body(BASE[kind]).id
        nvar = 32
        for k in range(nvar):
            if k == 0 or not realistic:
                mv = build_model(kind, c.kp, c.kd, c.sim_dt)
            else:
                r = self.rng
                cond = realism.random_conditions(r)
                cond.wind = (0.0, 0.0)
                mv = build_model(kind, c.kp, c.kd, c.sim_dt, cond,
                                 strength=r.uniform(0.85, 1.05), k_scale=r.uniform(0.92, 1.08))
                mv.geom_friction[:, 0] *= r.uniform(0.75, 1.25)
                mv.body_mass[base_id] *= r.uniform(0.9, 1.25)
                mv.body_ipos[base_id] += r.uniform(-0.03, 0.03, 3)
                g = r.uniform(0.9, 1.1)
                mv.actuator_gainprm[:, 4] *= g          # kp
                mv.actuator_gainprm[:, 6] *= r.uniform(0.85, 1.15)  # kd
                mv.actuator_gainprm[:, 0] *= r.uniform(0.9, 1.1)    # winding resistance
                dof = slice(6, None)
                mv.dof_frictionloss[dof] *= r.uniform(0.5, 1.5)
                mv.dof_damping[dof] *= r.uniform(0.7, 1.3)
                mv.dof_armature[dof] *= r.uniform(0.8, 1.2)
            self.variants.append(mv)
        self.models = [self.variants[i % nvar] for i in range(n)]
        self.delay = np.zeros(n, dtype=int)
        self.enc_bias = np.zeros((n, 12))
        self.gyro_bias = np.zeros((n, 3))
        self.last_tau = np.zeros((n, 12))
        self.st_out = np.zeros((n, c.decimation, self.nstate))
        self.sens_out = np.zeros((n, c.decimation, m.nsensordata))
        self.state = np.tile(self.state0, (n, 1))
        self.ctrl = np.zeros((n, m.nu))
        self.last_action = np.zeros((n, 12))
        self.last_action2 = np.zeros((n, 12))
        self.last_qd = np.zeros((n, 12))
        self.cmd = np.zeros((n, 3))
        self.cmd_s = np.zeros((n, 3))      # slew-limited command that the reference gait follows
        self.period = GAIT[kind].period
        self.steps = np.zeros(n, dtype=int)
        self.cmd_timer = np.zeros(n)
        self.air = np.zeros((n, 4))
        self.phase = np.zeros(n)
        self.ep_ret = np.zeros(n)
        self.push_timer = self.rng.uniform(4, 8, n)
        self.reset_idx(np.arange(n))
        self.ep_returns, self.ep_lengths = [], []

    # ---- helpers --------------------------------------------------------
    def _sample_cmd(self, idx):
        lo = np.array([r[0] for r in self.cfg.cmd_range])
        hi = np.array([r[1] for r in self.cfg.cmd_range])
        cmd = self.rng.uniform(lo, hi, (len(idx), 3))
        r = self.rng.random(len(idx))
        cmd[r < 0.1] = 0.0                                  # stand still sometimes
        cmd[(r >= 0.1) & (r < 0.25), 1:] = 0.0                # pure forward/back
        self.cmd[idx] = cmd
        self.cmd_timer[idx] = self.rng.uniform(3, 7, len(idx))

    def reset_idx(self, idx):
        if len(idx) == 0:
            return
        s = np.tile(self.state0, (len(idx), 1))
        yaw = self.rng.uniform(-np.pi, np.pi, len(idx))
        s[:, self.qo + 3] = np.cos(yaw / 2)
        s[:, self.qo + 6] = np.sin(yaw / 2)
        s[:, self.qo + 0:self.qo + 2] = self.rng.uniform(-1, 1, (len(idx), 2))
        s[:, self.qo + self.jq] += self.rng.uniform(-0.1, 0.1, (len(idx), 12))
        s[:, self.vo:self.vo + 6] = self.rng.uniform(-0.3, 0.3, (len(idx), 6))
        self.state[idx] = s
        self.last_action[idx] = 0
        self.last_action2[idx] = 0
        self.last_qd[idx] = 0
        self.steps[idx] = 0
        self.air[idx] = 0
        self.phase[idx] = self.rng.random(len(idx))
        self.ctrl[idx] = self.default
        if self.realistic:
            # motors start warm or cold; control delay of 1 to 8 physics steps (4 to 32 ms)
            s[:, self.ao:] = self.rng.uniform(0, 40, (len(idx), self.m.na))
            self.state[idx] = s
            self.delay[idx] = self.rng.integers(1, 9, len(idx))
            self.enc_bias[idx] = self.rng.uniform(-ENCODER_BIAS, ENCODER_BIAS, (len(idx), 12))
            self.gyro_bias[idx] = self.rng.uniform(-GYRO_BIAS, GYRO_BIAS, (len(idx), 3))
        self._sample_cmd(idx)
        self.cmd_s[idx] = 0.0

    def _parts(self, state):
        q = state[:, self.qo:self.qo + self.m.nq]
        v = state[:, self.vo:self.vo + self.m.nv]
        return q, v

    def observe(self, state=None):
        state = self.state if state is None else state
        q, v = self._parts(state)
        quat = q[:, 3:7]
        grav = quat_rotate_inv(quat, np.tile([0, 0, -1.0], (len(q), 1)))
        angvel = v[:, 3:6]                     # free joint angular velocity is in body frame
        jq, jv = q[:, self.jq], v[:, self.jv]
        if self.realistic:                     # IMU and encoder noise
            u = lambda *sh: self.rng.uniform(-1, 1, sh)
            n = len(q)
            angvel = angvel + NOISE.ang_vel * u(n, 3) + self.gyro_bias
            grav = grav + NOISE.gravity * u(n, 3)
            jq = (jq + NOISE.joint_pos * u(n, 12) + self.enc_bias
                  - 0.5 * BACKLASH * np.sign(self.last_tau))
            jv = jv + NOISE.joint_vel * u(n, 12)
        ph = 2 * np.pi * self.phase
        return np.concatenate([
            angvel * 0.25, grav, self.cmd_s * np.array([2.0, 2.0, 0.25]),
            jq - self.default, jv * 0.05, self.last_action,
            np.sin(ph)[:, None], np.cos(ph)[:, None],
        ], 1).astype(np.float32)

    # ---- step -----------------------------------------------------------
    def step(self, action):
        c, m = self.cfg, self.m
        action = np.clip(action, -5, 5)
        dv = np.clip(self.cmd - self.cmd_s, -2.0 * self.dt, 2.0 * self.dt)
        dv[:, 2] = np.clip(self.cmd[:, 2] - self.cmd_s[:, 2], -6 * self.dt, 6 * self.dt)
        self.cmd_s += dv
        ctrl = np.zeros((self.n, c.decimation, m.nu))
        for k in range(c.decimation):
            ph = (self.phase + (k + 1) * c.sim_dt / self.period) % 1.0
            ref = reference_q(self.kind, self.cmd_s, ph)
            target = ref + c.action_scale * action
            # control delay of d physics steps: substep k still runs the action from one
            # (k < d) or two (k < d - decimation) policy steps ago
            d = self.delay[:, None]
            a = np.where(k < d - c.decimation, self.last_action2, np.where(k < d, self.last_action, action))
            ctrl[:, k, self.act_idx] = ref + c.action_scale * a
        self.roll.rollout(self.models, self.datas, np.ascontiguousarray(self.state),
                          ctrl,
                          nstep=c.decimation, skip_checks=True, state=self.st_out,
                          sensordata=self.sens_out)
        st, sens = self.st_out, self.sens_out
        new = st[:, -1].copy()
        self.state = new
        self.phase = (self.phase + self.dt / self.period) % 1.0
        q, v = self._parts(new)
        quat = q[:, 3:7]
        vlin = quat_rotate_inv(quat, v[:, 0:3])
        angvel = v[:, 3:6]
        grav = quat_rotate_inv(quat, np.tile([0, 0, -1.0], (self.n, 1)))
        jq, jv = q[:, self.jq], v[:, self.jv]
        touch = sens[:, :, 0:4].max(1) > 1.0
        foot_z = sens[:, -1, 4:16].reshape(-1, 4, 3)[:, :, 2]
        foot_v = sens[:, -1, 16:28].reshape(-1, 4, 3)
        tau = sens[:, -1, self.tau_sens]          # torque the motors actually delivered
        self.last_tau = tau
        power = np.sum(np.clip(tau * jv, 0, None), 1)  # positive mechanical power, W

        cmd = self.cmd_s
        moving = np.linalg.norm(cmd, axis=1) > 0.1
        lin_err = np.sum((cmd[:, :2] - vlin[:, :2]) ** 2, 1)
        ang_err = (cmd[:, 2] - angvel[:, 2]) ** 2
        first = touch & (self.air > 0)
        self.air += self.dt
        air_rew = np.sum(np.clip(self.air - 0.1, 0, c.air_time) * first, 1) * moving
        self.air[touch] = 0.0
        swing_h = np.sum(np.clip(foot_z - FOOT_R[self.kind], 0, 0.1) * ~touch, 1)
        slip = np.sum(touch * np.sum(foot_v[:, :, :2] ** 2, 2), 1)
        hip_dev = np.sum(np.abs(jq[:, 0::3] - self.default[0::3]), 1)
        pose_dev = np.sum(np.abs(jq - self.default), 1)
        limits = np.sum(np.clip(self.jnt_lo + 0.05 - jq, 0, None) + np.clip(jq - self.jnt_hi + 0.05, 0, None), 1)
        height = q[:, 2]
        # trot clock: FL+RR in stance during the first half of the cycle, FR+RL in the second
        rhythm = np.mean(touch == stance_mask(self.phase), 1)

        terms = {
            "track_lin": 1.5 * np.exp(-lin_err / 0.25),
            "track_ang": 0.8 * np.exp(-ang_err / 0.25),
            "lin_z": -2.0 * v[:, 2] ** 2,
            "ang_xy": -0.05 * np.sum(angvel[:, :2] ** 2, 1),
            "orient": -5.0 * np.sum(grav[:, :2] ** 2, 1),
            "height": -20.0 * (height - c.base_height) ** 2,
            "torque": -2e-4 * np.sum((tau / self.tau_lim * 25) ** 2, 1),
            "power": -2e-4 * power * (25.0 / self.tau_lim.max()),
            "act_rate": -0.01 * np.sum((action - self.last_action) ** 2, 1),
            "joint_acc": -2.5e-7 * np.sum(((jv - self.last_qd) / self.dt) ** 2, 1),
            "air": 1.0 * air_rew,
            "rhythm": 0.4 * rhythm,
            "swing_h": 0.5 * swing_h * moving,
            "slip": -0.1 * slip,
            "hip": -0.3 * hip_dev,
            "limits": -2.0 * limits,
        }
        r = sum(terms.values())
        self.last_action2 = self.last_action
        self.last_action = action
        self.last_qd = jv

        fell = (grav[:, 2] > -0.5) | (height < c.base_height * 0.5)
        self.steps += 1
        timeout = self.steps >= self.max_steps
        r = np.where(fell, -10.0, r) * self.dt
        self.ep_ret += r
        done = fell | timeout

        # random pushes and command changes
        self.push_timer -= self.dt
        pidx = np.nonzero(self.push_timer < 0)[0]
        if len(pidx):
            self.state[pidx, self.vo:self.vo + 2] += self.rng.uniform(-1.3, 1.3, (len(pidx), 2))
            self.push_timer[pidx] = self.rng.uniform(4, 8, len(pidx))
        self.cmd_timer -= self.dt
        self._sample_cmd(np.nonzero(self.cmd_timer < 0)[0])

        didx = np.nonzero(done)[0]
        if len(didx):
            self.ep_returns.extend(self.ep_ret[didx].tolist())
            self.ep_lengths.extend(self.steps[didx].tolist())
            self.ep_ret[didx] = 0
            self.reset_idx(didx)
        info = {"terms": terms, "timeout": timeout, "lin_err": lin_err, "ang_err": ang_err, "fell": fell}
        return self.observe(), r.astype(np.float32), done, info
