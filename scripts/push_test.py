"""Robustness: walk around while getting random shoves; count falls per controller.

    uv run python scripts/push_test.py --walker rl
"""

import argparse

import mujoco
import numpy as np

from robo_dog_football import scene
from robo_dog_football.gait import TrotController

ap = argparse.ArgumentParser()
ap.add_argument("--walker", default="rl", choices=["rl", "scripted"])
ap.add_argument("--seconds", type=float, default=40)
ap.add_argument("--push", type=float, default=1.0, help="max shove, m/s of base velocity")
args = ap.parse_args()
if args.walker == "rl":
    from robo_dog_football.rl_walker import RLWalker as Walker
else:
    Walker = TrotController

rng = np.random.default_rng(0)
m = scene.build()
d = mujoco.MjData(m)
bots = {"go2": Walker(m, d, "home/", "go2"), "a2": Walker(m, d, "away/", "a2")}
start = {"go2": (-2.0, 1.2), "a2": (-2.0, -1.2)}
for k, b in bots.items():
    b.reset(*start[k], 0)
d.qpos[0:3] = [3.5, 2.3, 0.11]
mujoco.mj_forward(m, d)
falls = {k: 0 for k in bots}
dt = m.opt.timestep
cmd = {k: (0.6, 0, 0) for k in bots}
for i in range(int(args.seconds / dt)):
    t = i * dt
    if i % int(1.0 / dt) == 0:
        for k in bots:
            cmd[k] = (rng.uniform(-0.3, 1.2), rng.uniform(-0.3, 0.3), rng.uniform(-1.5, 1.5))
    if i % int(2.0 / dt) == int(1.5 / dt):
        for k, b in bots.items():  # shove sideways/forward
            d.qvel[b.free_dof:b.free_dof + 2] += rng.uniform(-args.push, args.push, 2)
    for k, b in bots.items():
        x, y, yaw = b.pose()
        # steer back towards the middle so they stay on the pitch
        if abs(x) > 2.8 or abs(y) > 1.8:
            ang = np.arctan2(-y, -x) - yaw
            ang = (ang + np.pi) % (2 * np.pi) - np.pi
            b.set_command(0.5, 0, 2.0 * ang)
        else:
            b.set_command(*cmd[k])
        b.step(dt)
    mujoco.mj_step(m, d)
    for k, b in bots.items():
        if b.fallen():
            falls[k] += 1
            x, y, yaw = b.pose()
            b.reset(x, y, yaw)
print(args.walker, f"push={args.push}", "falls in", args.seconds, "s:", falls)
