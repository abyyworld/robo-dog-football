"""Learned walking controller: runs a trained PPO policy (numpy only) behind the same
velocity-command interface as the scripted TrotController.

The policy outputs corrections on top of a reference trot (residual RL); joint targets are
tracked by a PD loop every physics step, like the robots' low-level motor control."""

from pathlib import Path

import numpy as np

from .gait import LEGS, TrotController
from .gait import CONFIGS as GAIT
from .realism import BACKLASH, ENCODER_BIAS, GYRO_BIAS, NOISE
from .rl.reference import reference_q
from .rl.walk_env import WALK_CONFIGS

POLICY_DIR = Path(__file__).resolve().parent.parent.parent / "policies"


def _quat_rotate_inv(q, v):
    w, u = q[0], -q[1:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class MLPPolicy:
    def __init__(self, path):
        z = np.load(path)
        self.mean, self.std = z["obs_mean"], np.sqrt(z["obs_var"] + 1e-8)
        n = len([k for k in z.files if k.startswith("w")])
        self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]

    def __call__(self, obs):
        obs = obs[..., :len(self.mean)]   # older players were trained without the last inputs
        x = np.clip((obs - self.mean) / self.std, -5, 5)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
        return x


class RLWalker(TrotController):
    def __init__(self, model, data, prefix, kind, policy_path=None, realistic=True, seed=0):
        super().__init__(model, data, prefix, kind)
        self.realistic = realistic
        self.rng = np.random.default_rng(seed)
        # policy output reaches the motor drivers this much later
        self.delay = self.rng.uniform(*NOISE.control_delay) if realistic else 0.0
        # fixed calibration offsets of this robot's joint encoders and gyro
        self.enc_bias = self.rng.uniform(-ENCODER_BIAS, ENCODER_BIAS, 12) if realistic else np.zeros(12)
        self.gyro_bias = self.rng.uniform(-GYRO_BIAS, GYRO_BIAS, 3) if realistic else np.zeros(3)
        self.pending = []                # (time left, action) waiting to reach the drivers
        self.wcfg = WALK_CONFIGS[kind]
        self.policy = MLPPolicy(policy_path or POLICY_DIR / f"{kind}_walk.npz")
        self.default = np.tile(np.array(self.wcfg.default), 4)
        self.qa = np.concatenate([self.qadr[l] for l in LEGS])
        self.da = np.concatenate([self.dadr[l] for l in LEGS])
        self.acts = np.concatenate([self.act[l] for l in LEGS])
        self.lo = model.actuator_ctrlrange[self.acts, 0]
        self.hi = model.actuator_ctrlrange[self.acts, 1]
        self.policy_dt = self.wcfg.sim_dt * self.wcfg.decimation
        self.last_action = np.zeros(12)
        self.target_q = self.default.copy()
        self.clock = 0.0
        self.gphase = 0.0
        self.period = GAIT[kind].period
        self.action = np.zeros(12)

    def reset(self, x, y, yaw):
        q = self.d.qpos
        q[self.free_qpos:self.free_qpos + 3] = [x, y, self.wcfg.base_height + 0.02]
        q[self.free_qpos + 3:self.free_qpos + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.qvel[self.free_dof:self.free_dof + 6] = 0
        q[self.qa] = self.default
        self.d.qvel[self.da] = 0
        self.cmd[:] = 0
        self.target[:] = 0
        self.last_action[:] = 0
        self.action[:] = 0
        self.target_q = self.default.copy()
        self.clock = 0.0
        self.pending = []

    def set_command(self, vx, vy, wz):
        lo = [r[0] for r in self.wcfg.cmd_range]
        hi = [r[1] for r in self.wcfg.cmd_range]
        self.target = np.clip([vx, vy, wz], lo, hi)

    def _observe(self):
        q = self.d.qpos[self.free_qpos + 3:self.free_qpos + 7]
        v = self.d.qvel
        grav = _quat_rotate_inv(q, np.array([0, 0, -1.0]))
        angvel = v[self.free_dof + 3:self.free_dof + 6].copy()
        jq, jv = self.d.qpos[self.qa].copy(), v[self.da].copy()
        if self.realistic:                     # IMU and joint encoder noise
            u = lambda k: self.rng.uniform(-1, 1, k)
            angvel += NOISE.ang_vel * u(3) + self.gyro_bias
            grav = grav + NOISE.gravity * u(3)
            jq += NOISE.joint_pos * u(12) + self.enc_bias
            jq -= 0.5 * BACKLASH * np.sign(self.d.actuator_force[self.acts])
            jv += NOISE.joint_vel * u(12)
        ph = 2 * np.pi * self.gphase
        return np.concatenate([
            angvel * 0.25, grav, self.cmd * np.array([2.0, 2.0, 0.25]),
            jq - self.default, jv * 0.05, self.last_action,
            [np.sin(ph), np.cos(ph)],
        ])

    def step(self, dt):
        self.clock -= dt
        if self.clock <= 0:
            self.clock += self.policy_dt
            pd = self.policy_dt
            dv = np.clip(self.target - self.cmd, -2.0 * pd, 2.0 * pd)
            dv[2] = np.clip(self.target[2] - self.cmd[2], -6 * pd, 6 * pd)
            self.cmd += dv
            a = np.clip(self.policy(self._observe()), -5, 5)
            self.last_action = a
            self.pending.append([self.delay, a])
        for p in self.pending:
            p[0] -= dt
        while self.pending and self.pending[0][0] <= 0:
            self.action = self.pending.pop(0)[1]
        self.gphase = (self.gphase + dt / self.period) % 1.0
        ref = reference_q(self.cfg.kind, self.cmd[None], np.array([self.gphase]))[0]
        self.target_q = ref + self.wcfg.action_scale * self.action
        if getattr(self, "limp", False):       # lying after a fall: hold the joints where they are
            self.target_q = self.d.qpos[self.qa].copy()
        if getattr(self, "pd_mode", False):    # the motor driver runs the PD loop
            self.d.ctrl[self.acts] = self.target_q
            return
        tau = self.wcfg.kp * (self.target_q - self.d.qpos[self.qa]) - self.wcfg.kd * self.d.qvel[self.da]
        self.d.ctrl[self.acts] = np.clip(tau, self.lo, self.hi)
