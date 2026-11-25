"""Checks the physical models against their target numbers.

- ball: drop from 2 m (bounce height and restitution), roll at 3 m/s (deceleration),
  kick at 8 m/s with and without air (drag)
- motors: torque at the joint versus joint speed, full and low battery
- heat: winding temperature after holding a stance torque

    uv run python scripts/check_realism.py
"""

import mujoco
import numpy as np

from robo_dog_football import realism
from robo_dog_football.realism import BALL, Conditions


def ball_model(cond):
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.001
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    realism.set_world(spec, cond)
    s = realism.SURFACES[cond.surface]
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1],
                            friction=[s.foot_friction, 0.01, 0.005], condim=3)
    b = spec.worldbody.add_body(name="ball", pos=[0, 0, BALL.radius])
    b.add_freejoint()
    realism.make_ball_geom(b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE), cond)
    return spec.compile()


def drop(cond, h=2.0):
    m = ball_model(cond)
    d = mujoco.MjData(m)
    d.qpos[2] = h + BALL.radius
    top, falling, bounced = 0.0, True, False
    for _ in range(4000):
        mujoco.mj_step(m, d)
        if falling and d.qvel[2] > 0:
            falling, bounced = False, True
        if bounced:
            top = max(top, d.qpos[2] - BALL.radius)
            if d.qvel[2] < 0:
                break
    return top, np.sqrt(top / h)


def roll(cond, v0=3.0, air=True):
    if not air:
        cond = Conditions(**{**cond.__dict__, "pressure": 1.0})
    m = ball_model(cond)
    d = mujoco.MjData(m)
    d.qvel[0] = v0
    d.qvel[4] = v0 / BALL.radius     # rolling without slip
    for _ in range(50):
        mujoco.mj_step(m, d)
    v1, t1 = d.qvel[0], d.time
    for _ in range(1000):
        mujoco.mj_step(m, d)
    return (v1 - d.qvel[0]) / (d.time - t1)


def kick(cond, v0=8.0, air=True):
    """Ball in flight (no ground): drag deceleration at v0."""
    if not air:
        cond = Conditions(**{**cond.__dict__, "pressure": 1.0})
    m = ball_model(cond)
    m.opt.gravity[:] = 0
    d = mujoco.MjData(m)
    d.qpos[2] = 5
    d.qvel[0] = v0
    mujoco.mj_step(m, d)
    v = d.qvel[0]
    for _ in range(100):
        mujoco.mj_step(m, d)
    return (v - d.qvel[0]) / (100 * m.opt.timestep)


def motor_curve(kind, part, soc):
    cond = Conditions(soc={kind: soc, "go2": soc, "a2": soc})
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.001
    b = spec.worldbody.add_body()
    b.add_joint(name="j", type=mujoco.mjtJoint.mjJNT_HINGE)
    b.add_geom(size=[0.05, 0, 0], mass=1)
    a = spec.add_actuator(name=f"x_{part}", target="j", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    realism.set_motors(spec, kind, "torque", cond)
    m = spec.compile()
    d = mujoco.MjData(m)
    mot = realism.MOTORS[kind][part]
    out = []
    for frac in (0, 0.25, 0.5, 0.75, 0.9, 1.0):
        w = frac * mot.no_load_speed
        mujoco.mj_resetData(m, d)
        for _ in range(50):
            d.qvel[0] = w
            d.ctrl[0] = 1e3
            mujoco.mj_step(m, d)
        out.append((round(w, 1), round(float(d.actuator_force[0]), 1)))
    return cond.battery_voltage(kind), out


def heat(kind, part, torque, seconds, air_temp):
    cond = Conditions(air_temp=air_temp)
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    b = spec.worldbody.add_body()
    b.add_joint(name="j", type=mujoco.mjtJoint.mjJNT_HINGE)
    b.add_geom(size=[0.05, 0, 0], mass=1)
    spec.add_actuator(name=f"x_{part}", target="j", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    realism.set_motors(spec, kind, "torque", cond)
    m = spec.compile()
    d = mujoco.MjData(m)
    for _ in range(int(seconds / m.opt.timestep)):
        d.qvel[0] = 0
        d.ctrl[0] = torque
        mujoco.mj_step(m, d)
    return air_temp + d.act[0]


def main():
    for surf in realism.SURFACES:
        for t in (0, 20, 35):
            c = Conditions(surface=surf, air_temp=t)
            h, e = drop(c)
            print(f"ball {surf:6s} {t:2d} C: pressure {c.ball_gauge_pressure() / 1e5:.2f} bar, "
                  f"drop 2 m -> {h:.2f} m (e {e:.2f}, target {c.ball_restitution():.2f}), "
                  f"roll decel {roll(c):.2f} m/s^2 (no air {roll(c, air=False):.2f}, "
                  f"target {realism.SURFACES[surf].ball_rolling_decel}), "
                  f"drag at 8 m/s {kick(c):.2f} m/s^2 (target {0.5 * c.air_density * BALL.drag_coef * 3.1416 * BALL.radius ** 2 * 64 / BALL.mass:.2f}), air {c.air_density:.3f} kg/m^3")
    for label, c in (("turf, rain", Conditions(surface="turf", wet=True)),
                     ("turf, soft ball 0.6 bar", Conditions(surface="turf", ball_inflation=0.6e5)),
                     ("turf, hard ball 1.1 bar", Conditions(surface="turf", ball_inflation=1.1e5))):
        h, e = drop(c)
        print(f"ball {label}: drop 2 m -> {h:.2f} m (e {e:.2f}), roll decel {roll(c, air=False):.2f} m/s^2, "
              f"mass {c.ball_mass:.3f} kg, foot grip {c.foot_friction:.2f}")
    for kind in ("go2", "a2"):
        for part in ("thigh", "calf"):
            for soc in (1.0, 0.2):
                v, curve = motor_curve(kind, part, soc)
                print(f"{kind} {part} battery {soc:.0%} ({v:.1f} V): speed rad/s, torque N m {curve}")
    for kind, part, tq in (("go2", "calf", 15.0), ("a2", "calf", 60.0)):
        for t in (20, 35):
            print(f"{kind} {part} holding {tq} N m for 60 s at {t} C: winding "
                  f"{heat(kind, part, tq, 60, t):.1f} C; 600 s: {heat(kind, part, tq, 600, t):.1f} C")


if __name__ == "__main__":
    main()
