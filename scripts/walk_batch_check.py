"""Walking check on 512 robots at once with full realism randomisation (weather, surfaces and
bumps, battery, motor spread, sensor noise and bias, control delay, shoves).

    uv run python scripts/walk_batch_check.py --robot go2 --policy-tag _ideal
"""

import argparse

import numpy as np

from robo_dog_football.rl.match_env import BatchMLP
from robo_dog_football.rl.walk_env import WalkEnv
from robo_dog_football.rl_walker import POLICY_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--robot", default="go2", choices=["go2", "a2"])
ap.add_argument("--policy-tag", default="")
ap.add_argument("--ideal", action="store_true")
ap.add_argument("--steps", type=int, default=500)
a = ap.parse_args()

pol = BatchMLP(POLICY_DIR / f"{a.robot}_walk{a.policy_tag}.npz")
env = WalkEnv(a.robot, 512, 8, seed=3, realistic=not a.ideal)
obs = env.observe()
falls, errs = 0, []
for _ in range(a.steps):
    obs, _, _, info = env.step(np.clip(pol(obs), -5, 5))
    falls += info["fell"].sum()
    errs.append(info["lin_err"].mean())
minutes = 512 * a.steps * env.dt / 60
print(f"{a.robot} walker{a.policy_tag or ' (current)'}: falls per robot-minute {falls / minutes:.3f}, "
      f"speed tracking error {np.mean(errs):.3f} m^2/s^2")
