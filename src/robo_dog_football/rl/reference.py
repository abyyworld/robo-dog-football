"""Vectorised reference trot: velocity command + gait phase -> joint position targets.

The learned policy adds corrections on top of this ("residual RL"), so training starts
from a robot that already walks. Same foot paths as the scripted TrotController.
"""

import numpy as np

from ..gait import CONFIGS, RobotConfig

LEGS = ("FL", "FR", "RL", "RR")
OFFSET = np.array([0.0, 0.5, 0.5, 0.0])          # FL+RR together, FR+RL half a cycle later
FRONT = np.array([1, 1, -1, -1])
SIDE = np.array([1, -1, 1, -1])


def leg_ik(x, y, z, side, cfg: RobotConfig):
    """Vectorised leg IK. x, y, z, side: arrays of the same shape. Returns (..., 3)."""
    l1 = side * cfg.hip_offset
    d2 = np.maximum(y * y + z * z - l1 * l1, 1e-6)
    d = np.sqrt(d2)
    q1 = np.arctan2(z, y) + np.arctan2(d, l1)
    L1, L2 = cfg.thigh, cfg.calf
    r2 = np.clip(x * x + d2, (L1 - L2) ** 2 + 1e-4, (L1 + L2 - 1e-3) ** 2)
    c = np.clip((L1 * L1 + L2 * L2 - r2) / (2 * L1 * L2), -1, 1)
    q3 = -(np.pi - np.arccos(c))
    x0, z0 = -L2 * np.sin(q3), -L1 - L2 * np.cos(q3)
    q2 = np.arctan2(x, -d) - np.arctan2(x0, z0)
    q2 = (q2 + np.pi) % (2 * np.pi) - np.pi
    return np.stack([q1, q2, q3], -1)


def stance_mask(phase):
    """(n,) phase in [0, 1) -> (n, 4) bool, True where the leg should be on the ground."""
    return ((phase[:, None] + OFFSET) % 1.0) < 0.5


def reference_q(kind, cmd, phase):
    """cmd (n, 3), phase (n,) -> joint targets (n, 12) in FL, FR, RL, RR x (hip, thigh, calf)."""
    cfg = CONFIGS[kind]
    n = len(phase)
    ph = (phase[:, None] + OFFSET) % 1.0                       # (n, 4)
    hx = FRONT * cfg.hip_x                                      # hip joint position in base
    hy = SIDE * cfg.hip_y
    ny = hy + SIDE * cfg.hip_offset                             # nominal foot y
    ts = cfg.period / 2
    vx = cmd[:, 0:1] - cmd[:, 2:3] * ny                         # per-leg ground speed
    vy = cmd[:, 1:2] + cmd[:, 2:3] * hx
    stance = ph < 0.5
    s_st = ph / 0.5
    s_sw = (ph - 0.5) / 0.5
    k = s_sw - np.sin(2 * np.pi * s_sw) / (2 * np.pi)
    # stance: foot moves from +v*ts/2 to -v*ts/2; swing: back again along a cycloid
    off = np.where(stance, 0.5 - s_st, -0.5 + k)
    fx = hx + vx * ts * off
    fy = ny + vy * ts * off
    fz = np.where(stance, -cfg.height,
                  -cfg.height + cfg.swing_height * 0.5 * (1 - np.cos(2 * np.pi * s_sw)))
    q = leg_ik(fx - hx, fy - hy, fz, np.broadcast_to(SIDE, (n, 4)), cfg)  # (n, 4, 3)
    return q.reshape(n, 12)
