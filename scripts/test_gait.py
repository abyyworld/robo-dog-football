"""Quick check that each robot can stand, trot forward, sidestep and turn."""

import sys

import mujoco
import numpy as np

from robo_dog_football import scene
from robo_dog_football.gait import TrotController, leg_ik, CONFIGS

m = scene.build()
d = mujoco.MjData(m)

# IK sanity check against forward kinematics
for prefix, kind in (("home/", "go2"), ("away/", "a2")):
    c = CONFIGS[kind]
    ctl = TrotController(m, d, prefix, kind)
    ctl.reset(0, 0, 0)
    mujoco.mj_kinematics(m, d)
    base = d.xpos[ctl.base_id]
    for leg in ("FL", "RR"):
        b = ctl.calf_body[leg]
        foot = d.xpos[b] + d.xmat[b].reshape(3, 3) @ [0, 0, -c.calf]
        print(kind, leg, "fk", np.round(foot - base, 4), "want", np.round(ctl._nominal(leg), 4))

home = TrotController(m, d, "home/", "go2")
away = TrotController(m, d, "away/", "a2")
home.reset(-2, 1.0, 0)
away.reset(2, -1.0, np.pi)
d.qpos[0:3] = [0, 2, 0.11]
mujoco.mj_forward(m, d)
plan = [(1.0, (0, 0, 0)), (3.0, (0.8, 0, 0)), (2.0, (1.2, 0, 0)), (1.5, (0, 0.4, 0)),
        (2.0, (0.5, 0, 1.5)), (1.0, (0, 0, 0))]
dt = m.opt.timestep
t = 0.0
for dur, cmd in plan:
    logs = {"go2": [], "a2": []}
    for _ in range(int(dur / dt)):
        for ctl in (home, away):
            ctl.set_command(*cmd)
            ctl.step(dt)
        mujoco.mj_step(m, d)
        t += dt
        for ctl in (home, away):
            v, wz = ctl.base_vel()
            z = d.qpos[ctl.free_qpos + 2]
            logs[ctl.cfg.kind].append((v[0], v[1], wz, z, ctl.fallen()))
    for k, lg in logs.items():
        a = np.array(lg[len(lg) // 2:], dtype=float)
        print(f"t={t:4.1f} {k} cmd={cmd} v=({a[:,0].mean():.2f},{a[:,1].mean():.2f}) "
              f"wz={a[:,2].mean():.2f} z={a[:,3].mean():.3f} fallen={bool(a[:,4].any())}")
sys.exit(0)
