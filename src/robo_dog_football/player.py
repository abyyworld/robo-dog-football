"""High-level football player: game state -> velocity command (vx, vy, wz) in the body frame.

The output is exactly what Unitree's SportClient.Move(vx, vy, wz) takes on the real
Go2 / A2, so this layer can drive the real robots once ball and robot positions come
from a camera or motion capture.
"""

from dataclasses import dataclass

import numpy as np

from .scene import BALL_RADIUS, HALF_LENGTH, HALF_WIDTH


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


@dataclass
class Player:
    attack_dir: int        # +1 attacks the goal at +x, -1 the goal at -x
    nose: float            # distance from base centre to the front of the robot
    max_speed: float = 1.2
    turn_gain: float = 3.0
    avoid_radius: float = 1.0
    avoid_gain: float = 3.5

    mode: str = "approach"

    def act(self, pose, ball, ball_vel, opponent=None, opponent_dribbling=False):
        x, y, yaw = pose
        p = np.array([x, y])
        b = np.asarray(ball[:2]) + 0.35 * np.asarray(ball_vel[:2])  # lead the ball a little
        b[0] = np.clip(b[0], -HALF_LENGTH + 0.15, HALF_LENGTH - 0.15)
        b[1] = np.clip(b[1], -HALF_WIDTH + 0.15, HALF_WIDTH - 0.15)
        goal = np.array([self.attack_dir * (HALF_LENGTH + 0.3), 0.0])
        u = _unit(goal - b)                 # direction we want to push the ball
        perp = np.array([-u[1], u[0]])
        rel = p - b
        along = rel @ u                     # < 0 means we are behind the ball
        side = rel @ perp
        stand_off = BALL_RADIUS + self.nose + 0.05

        aligned = along < -0.05 and abs(side) < 0.18 and abs(_wrap(yaw - np.arctan2(u[1], u[0]))) < 0.45
        if self.mode == "dribble":
            # keep pushing until we lose the ball
            if along > 0.0 or abs(side) > 0.35 or along < -(stand_off + 0.6):
                self.mode = "approach"
        elif aligned and along > -(stand_off + 0.35):
            self.mode = "dribble"

        if self.mode == "dribble":
            target = b + u * 0.8
            face = u
            speed = self.max_speed
        else:
            behind = b - u * (stand_off + 0.15)
            if along > -stand_off * 0.6 and abs(side) < stand_off + 0.25:
                # we are next to or in front of the ball: walk around it, not through it
                s = 1.0 if side >= 0 else -1.0
                target = b + perp * s * (stand_off + 0.35) - u * 0.25
            else:
                target = behind
            to_t = target - p
            dist = np.linalg.norm(to_t)
            face = _unit(to_t) if dist > 0.9 else _unit(b - p)
            speed = np.clip(1.4 * dist, 0.0, self.max_speed)

        to_t = target - p
        v_world = _unit(to_t) * min(speed, 3.0 * np.linalg.norm(to_t))
        has_way = self.mode == "dribble" and not opponent_dribbling
        if opponent is not None and not has_way:
            # keep a safe distance from the other robot (needed on real hardware too);
            # the robot dribbling the ball has right of way
            away = p - np.asarray(opponent[:2])
            gap = np.linalg.norm(away)
            if gap < self.avoid_radius:
                push = _unit(away) * self.avoid_gain * (self.avoid_radius - gap)
                v_world = v_world - min(0.0, v_world @ _unit(away)) * _unit(away) + push
        heading_err = _wrap(np.arctan2(face[1], face[0]) - yaw)
        # walk slower while turning hard so the gait stays tidy
        v_world *= np.clip(1.2 - abs(heading_err) / 1.5, 0.3, 1.0)
        c, s_ = np.cos(yaw), np.sin(yaw)
        vx = c * v_world[0] + s_ * v_world[1]
        vy = -s_ * v_world[0] + c * v_world[1]
        wz = self.turn_gain * heading_err
        return vx, vy, wz
