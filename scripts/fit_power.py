"""Fits each robot's winding resistance to measured power draw.

Go2: standing 119 W and walking at 0.5 m/s 191 W (battery current measured with the factory
controller, arXiv 2509.01765). A2: about 180 W walking unloaded at 1.1 m/s (official runtime:
more than 5 h and about 20 km on 907 Wh).

Runs the RL walker in place and at speed, records sum(I^2) = sum((tau/K)^2) and positive and
negative mechanical power, and solves P = idle + R sum(I^2) + mech for R.

    uv run python scripts/fit_power.py
"""

import numpy as np

from robo_dog_football import realism
from robo_dog_football.match import Match


def measure(kind, vx, seconds=5.0):
    mt = Match(kind, "a2" if kind == "go2" else "go2", seed=1, walker="rl")
    mt.robots[1].reset(0, 2.0, 0.0)
    rob, pw = mt.robots[0], mt.power[0]
    rob.reset(-3.4, 0, 0.0)
    rows = []

    def step_control(dt):
        rob.set_command(vx, 0, 0)
        mt.robots[1].set_command(0, 0, 0)
    mt.step_control = step_control
    orig = pw.step

    def rec(m, d, dt):
        tau = d.actuator_force[pw.acts]
        w = d.qvel[pw.dofs]
        mech = tau * w
        rows.append((np.sum((tau / pw.K) ** 2),
                     np.sum(np.where(mech > 0, mech, pw.bat.regen_eff * mech))))
        orig(m, d, dt)
    pw.step = rec
    mt.run(seconds / 3)                         # get up to speed
    x0, n0 = rob.pose()[0], len(rows)
    mt.run(seconds * 2 / 3)
    r = np.array(rows[n0:])
    v = (rob.pose()[0] - x0) / (seconds * 2 / 3)
    return r[:, 0].mean(), r[:, 1].mean(), v


def main():
    for kind, cases in (("go2", ((0.0, 119.0), (0.5, 191.0))), ("a2", ((0.0, None), (1.1, 180.0)))):
        bat = realism.BATTERIES[kind]
        res = []
        for vx, target in cases:
            i2, mech, v = measure(kind, vx)
            res.append((vx, target, i2, mech, v))
            print(f"{kind} cmd {vx} m/s (actual {v:.2f}): sum I^2 {i2:.1f} A^2, mech {mech:.1f} W")
        r0 = realism.MOTORS[kind]["hip"].resistance
        fits = [(t - bat.idle_power - mech) / i2 for vx, t, i2, mech, v in res if t]
        print(f"{kind}: R that would match the first measurement {fits[0]:.3f} ohm, model R {r0}")
        for vx, t, i2, mech, v in res:
            print(f"   at {vx} m/s: model {bat.idle_power + r0 * i2 + mech:.0f} W "
                  f"(idle {bat.idle_power:.0f}, copper {r0 * i2:.0f}, mechanical {mech:.0f}), measured {t}")


if __name__ == "__main__":
    main()
