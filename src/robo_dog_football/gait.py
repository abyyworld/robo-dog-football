"""Low-level locomotion: turns a velocity command (vx, vy, yaw rate) into joint torques.

This plays the same role as Unitree's built-in "sport mode" walking controller on the
real Go2 and A2, which also takes (vx, vy, wz). Here it is a model-based trot:
foot trajectories + leg inverse kinematics + joint PD + gravity feed-forward.
A learned (RL) walking policy can later replace this class with the same interface.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
PHASE_OFFSET = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}  # trot: diagonal pairs


@dataclass
class RobotConfig:
    kind: str
    hip_x: float          # hip joint position from base, forward
    hip_y: float          # hip joint position from base, sideways
    hip_offset: float     # sideways offset hip joint -> thigh joint
    thigh: float
    calf: float
    height: float         # nominal hip-to-foot-centre height while walking
    period: float         # trot cycle time (s)
    swing_height: float
    kp: tuple             # PD gains (hip, thigh, calf)
    kd: tuple
    max_v: tuple          # max (vx, vy, wz)
    max_acc: float        # command slew limit (m/s^2)
    raibert: float
    kv: float             # stance-sweep velocity feedback gain
    base: str             # base body name inside the robot model
    stand_z: float        # spawn height of the base


CONFIGS = {
    "go2": RobotConfig(
        kind="go2", hip_x=0.1934, hip_y=0.0465, hip_offset=0.0955, thigh=0.213, calf=0.213,
        height=0.28, period=0.32, swing_height=0.07, kp=(50, 50, 60), kd=(1.5, 1.5, 1.8),
        max_v=(1.25, 0.5, 2.5), max_acc=2.0, raibert=0.06, kv=1.0, base="base", stand_z=0.33,
    ),
    "a2": RobotConfig(
        kind="a2", hip_x=0.25944, hip_y=0.075113, hip_offset=0.12779, thigh=0.275, calf=0.275,
        height=0.40, period=0.34, swing_height=0.09, kp=(220, 220, 260), kd=(5, 5, 6),
        max_v=(1.6, 0.5, 2.0), max_acc=2.0, raibert=0.07, kv=1.0, base="base_link", stand_z=0.46,
    ),
}


def leg_ik(p, side, cfg: RobotConfig):
    """Foot position p (relative to the hip joint, base frame) -> (hip, thigh, calf) angles."""
    x, y, z = p
    l1 = side * cfg.hip_offset
    d2 = max(y * y + z * z - l1 * l1, 1e-6)
    d = np.sqrt(d2)
    q1 = np.arctan2(z, y) + np.arctan2(d, l1)
    L1, L2 = cfg.thigh, cfg.calf
    r2 = x * x + d2
    r2 = np.clip(r2, (L1 - L2) ** 2 + 1e-4, (L1 + L2 - 1e-3) ** 2)
    c = np.clip((L1 * L1 + L2 * L2 - r2) / (2 * L1 * L2), -1, 1)
    q3 = -(np.pi - np.arccos(c))
    x0, z0 = -L2 * np.sin(q3), -L1 - L2 * np.cos(q3)
    q2 = np.arctan2(x, -d) - np.arctan2(x0, z0)
    q2 = (q2 + np.pi) % (2 * np.pi) - np.pi
    return np.array([q1, q2, q3])


def quat_to_rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class TrotController:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, kind: str):
        self.m, self.d, self.cfg = model, data, CONFIGS[kind]
        self.prefix = prefix
        c = self.cfg
        self.base_id = model.body(f"{prefix}{c.base}").id
        self.free_qpos = model.jnt_qposadr[model.body_jntadr[self.base_id]]
        self.free_dof = model.jnt_dofadr[model.body_jntadr[self.base_id]]
        self.qadr, self.dadr, self.act, self.calf_body = {}, {}, {}, {}
        for leg in LEGS:
            j = [model.joint(f"{prefix}{leg}_{n}_joint").id for n in ("hip", "thigh", "calf")]
            self.qadr[leg] = np.array([model.jnt_qposadr[i] for i in j])
            self.dadr[leg] = np.array([model.jnt_dofadr[i] for i in j])
            self.act[leg] = np.array([model.actuator(f"{prefix}{leg}_{n}").id
                                      for n in ("hip", "thigh", "calf")])
            self.calf_body[leg] = model.body(f"{prefix}{leg}_calf").id
        self.hip = {leg: np.array([(1 if leg[0] == "F" else -1) * c.hip_x,
                                   (1 if leg[1] == "L" else -1) * c.hip_y, 0.0]) for leg in LEGS}
        self.side = {leg: (1 if leg[1] == "L" else -1) for leg in LEGS}
        self.mass = model.body_subtreemass[self.base_id]
        self.kp, self.kd = np.array(c.kp), np.array(c.kd)
        self.phase = 0.0
        self.cmd = np.zeros(3)     # smoothed command actually used
        self.target = np.zeros(3)  # command requested by the player
        self.swing_start = {leg: None for leg in LEGS}
        self.prev_stance = {leg: True for leg in LEGS}
        self.jac = np.zeros((3, model.nv))
        self.prev_qdes = {}

    # ---- state helpers -------------------------------------------------
    def pose(self):
        """(x, y, yaw) of the base in the world."""
        q = self.d.qpos[self.free_qpos:self.free_qpos + 7]
        return q[0], q[1], quat_to_rpy(q[3:7])[2]

    def base_vel(self):
        """Base velocity (vx, vy) in the yaw-aligned frame, and yaw rate."""
        v = self.d.qvel[self.free_dof:self.free_dof + 3]
        _, _, yaw = self.pose()
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]]), self.d.qvel[self.free_dof + 5]

    def fallen(self):
        q = self.d.qpos[self.free_qpos + 3:self.free_qpos + 7]
        r, p, _ = quat_to_rpy(q)
        # tilted over 60 degrees (as in training): the body's up axis has z below 0.5
        return np.cos(r) * np.cos(p) < 0.5

    def reset(self, x, y, yaw):
        c = self.cfg
        q = self.d.qpos
        q[self.free_qpos:self.free_qpos + 3] = [x, y, c.stand_z]
        q[self.free_qpos + 3:self.free_qpos + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.qvel[self.free_dof:self.free_dof + 6] = 0
        for leg in LEGS:
            q[self.qadr[leg]] = leg_ik(self._nominal(leg) - self.hip[leg], self.side[leg], c)
            self.d.qvel[self.dadr[leg]] = 0
        self.cmd[:] = 0
        self.target[:] = 0
        self.prev_qdes = {}
        self.phase = 0.0

    # ---- control --------------------------------------------------------
    def set_command(self, vx, vy, wz):
        mv = self.cfg.max_v
        self.target = np.array([np.clip(vx, -mv[0] * 0.6, mv[0]), np.clip(vy, -mv[1], mv[1]),
                                np.clip(wz, -mv[2], mv[2])])

    def _nominal(self, leg):
        h = self.hip[leg]
        return np.array([h[0], h[1] + self.side[leg] * self.cfg.hip_offset, -self.cfg.height])

    def step(self, dt):
        c = self.cfg
        # slew-limit the command so the body does not get jerked around
        dv = np.clip(self.target - self.cmd, -c.max_acc * dt, c.max_acc * dt)
        dv[2] = np.clip(self.target[2] - self.cmd[2], -6 * dt, 6 * dt)
        self.cmd += dv
        self.phase = (self.phase + dt / c.period) % 1.0
        vmeas, _ = self.base_vel()
        q = self.d.qpos[self.free_qpos + 3:self.free_qpos + 7]
        roll, pitch, _ = quat_to_rpy(q)
        ts = c.period / 2
        n_stance = 0
        targets = {}
        for leg in LEGS:
            ph = (self.phase + PHASE_OFFSET[leg]) % 1.0
            stance = ph < 0.5
            nom = self._nominal(leg)
            hx, hy = nom[0], nom[1]
            vb = self.cmd[:2] + np.clip(c.kv * (self.cmd[:2] - vmeas), -0.6, 0.6)
            vleg = np.array([vb[0] - self.cmd[2] * hy, vb[1] + self.cmd[2] * hx])
            if stance:
                s = ph / 0.5
                xy = nom[:2] + vleg * ts * (0.5 - s)
                z = nom[2]
                n_stance += 1
            else:
                s = (ph - 0.5) / 0.5
                start = nom[:2] - vleg * ts * 0.5
                end = nom[:2] + vleg * ts * 0.5 + c.raibert * (vmeas - self.cmd[:2])
                k = s - np.sin(2 * np.pi * s) / (2 * np.pi)
                xy = start + (end - start) * k
                z = nom[2] + c.swing_height * 0.5 * (1 - np.cos(2 * np.pi * s))
            # attitude correction: extend legs on the low side
            z += -0.6 * pitch * hx + 0.6 * roll * hy
            targets[leg] = (np.array([xy[0], xy[1], z]), stance)

        for leg, (p, stance) in targets.items():
            qdes = leg_ik(p - self.hip[leg], self.side[leg], c)
            qa, da = self.qadr[leg], self.dadr[leg]
            prev = self.prev_qdes.get(leg)
            qd_des = np.zeros(3) if prev is None else np.clip((qdes - prev) / dt, -30, 30)
            self.prev_qdes[leg] = qdes
            tau = (self.kp * (qdes - self.d.qpos[qa]) + self.kd * (qd_des - self.d.qvel[da])
                   + self.m.dof_damping[da] * qd_des)
            if stance and n_stance:
                foot = self.d.xpos[self.calf_body[leg]] + self.d.xmat[self.calf_body[leg]].reshape(3, 3) @ [0, 0, -c.calf]
                mujoco.mj_jac(self.m, self.d, self.jac, None, foot, self.calf_body[leg])
                f = np.array([0, 0, -self.mass * 9.81 / n_stance])
                tau += self.jac[:, da].T @ f
            lo = self.m.actuator_ctrlrange[self.act[leg], 0]
            hi = self.m.actuator_ctrlrange[self.act[leg], 1]
            self.d.ctrl[self.act[leg]] = np.clip(tau, lo, hi)
