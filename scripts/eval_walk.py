"""Compare walking controllers on the match pitch: velocity tracking and falls.

    uv run python scripts/eval_walk.py --walker rl
"""

import argparse

import mujoco
import numpy as np

from robo_dog_football import scene
from robo_dog_football.gait import TrotController

ap = argparse.ArgumentParser()
ap.add_argument("--walker", default="rl", choices=["rl", "scripted"])
ap.add_argument("--policy-dir", default="")
args = ap.parse_args()
if args.walker == "rl":
    from robo_dog_football import rl_walker
    from pathlib import Path
    if args.policy_dir:
        rl_walker.POLICY_DIR = Path(args.policy_dir)
    Walker = rl_walker.RLWalker
else:
    Walker = TrotController

m = scene.build()
d = mujoco.MjData(m)
bots = {"go2": Walker(m, d, "home/", "go2"), "a2": Walker(m, d, "away/", "a2")}
bots["go2"].reset(-2.5, 1.2, 0)
bots["a2"].reset(-2.5, -1.2, 0)
d.qpos[0:3] = [3, 2, 0.11]
mujoco.mj_forward(m, d)
plan = [(1.5, (0, 0, 0)), (3.0, (0.8, 0, 0)), (1.5, (1.2, 0, 0)), (2.0, (-0.4, 0, 0)),
        (2.0, (0, 0.4, 0)), (2.5, (0.5, 0, 1.5)), (2.0, (0, 0, -2.0)), (1.5, (0, 0, 0))]
dt = m.opt.timestep
falls = {k: 0 for k in bots}
for dur, cmd in plan:
    logs = {k: [] for k in bots}
    for i in range(int(dur / dt)):
        for k, b in bots.items():
            b.set_command(*cmd)
            b.step(dt)
        mujoco.mj_step(m, d)
        for k, b in bots.items():
            if b.fallen():
                falls[k] += 1
                x, y, yaw = b.pose()
                b.reset(x, y, yaw)
            if i > int(dur / dt) // 2:
                v, wz = b.base_vel()
                logs[k].append((v[0], v[1], wz))
    for k, lg in logs.items():
        a = np.mean(lg, 0)
        print(f"{args.walker:8s} {k:3s} cmd={cmd}  got=({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f})")
    # keep the robots on the pitch
    for k, b in bots.items():
        x, y, yaw = b.pose()
        if abs(x) > 3.2 or abs(y) > 2.0:
            b.reset(-2.5, 1.2 if k == "go2" else -1.2, 0)
print("falls", falls)
