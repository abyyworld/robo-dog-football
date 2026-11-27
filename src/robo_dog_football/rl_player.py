"""Learned football player (self-play PPO in the 2D sim), run in the MuJoCo match.

It builds the same egocentric observation as rl/soccer2d.py from the MuJoCo state, runs the
policy at 10 Hz, and sends (vx, vy, wz) to the walking layer.
"""

from pathlib import Path

import numpy as np

from .rl.soccer2d import MAX_BACK, MAX_FWD, MAX_SIDE, MAX_YAW, L, W, to_body
from .realism import LOOK_AFTER, LOOK_YAW_RATE
from .rl_walker import MLPPolicy

POLICY = Path(__file__).resolve().parent.parent.parent / "policies" / "player.npz"
KIND_ID = {"go2": 0, "a2": 1}


class RLPlayer:
    def __init__(self, side, path=None):
        self.side = side                 # 0 = home (attacks +x), 1 = away
        self.policy = MLPPolicy(path or POLICY)
        self.mode = "rl"
        self.last_act = np.zeros(3)
        self.cmd = (0.0, 0.0, 0.0)
        self.timer = 0.0

    def _observe(self, match):
        s, o = self.side, 1 - self.side
        sgn = 1.0 if s == 0 else -1.0
        me = match.robots[s]
        (x, y, yaw), ball, bvel, (xo, yo, yawo), vo_w = match.perceived(s)
        p = np.array([x, y]) * sgn
        po = np.array([xo, yo]) * sgn
        yaw_m = yaw + (0 if s == 0 else np.pi)
        yawo_m = yawo + (0 if s == 0 else np.pi)
        v, wz = me.base_vel()
        vo_world = vo_w * sgn
        b, bv = ball * sgn, bvel * sgn
        yy = np.array([yaw_m])

        def rel(q):
            return to_body((q - p)[None], yy)[0]

        kinds = [KIND_ID[k] for k in match.kinds]
        return np.concatenate([
            p / np.array([L, W]), [np.sin(yaw_m), np.cos(yaw_m)], [v[0], v[1], wz],
            rel(b), to_body(bv[None], yy)[0], b / np.array([L, W]),
            rel(po), [np.sin(yawo_m - yaw_m), np.cos(yawo_m - yaw_m)], to_body(vo_world[None], yy)[0],
            rel(np.array([L, 0.0])), rel(np.array([-L, 0.0])),
            [kinds[s], kinds[o]], self.last_act,
            match.track.features()[0, s] if match.realistic else [1.0, 0.0],
        ]).astype(np.float32)

    def act_match(self, match, dt):
        self.timer -= dt
        if self.timer <= 0:
            self.timer += 0.1
            a = np.clip(self.policy(self._observe(match)), -1, 1)
            self.last_act = a
            k = KIND_ID[match.kinds[self.side]]
            vx = a[0] * MAX_FWD[k] if a[0] > 0 else a[0] * MAX_BACK
            self.cmd = (vx, a[1] * MAX_SIDE, a[2] * MAX_YAW)
        if match.realistic and match.track.since[0, self.side] > LOOK_AFTER["rl"]:
            return (0.0, 0.0, LOOK_YAW_RATE)    # lost the ball: turn on the spot to find it
        return self.cmd
