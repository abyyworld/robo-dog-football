"""Fit the sim's motor, heat and battery numbers to a log of the real robot
(from log_lowstate.py), and print them ready to paste into realism.py.

What it fits:
- idle power and winding resistance R: battery power = idle + R sum((tau / K)^2) + mechanical
  power (least squares; K is the joint motor constant already in realism.py, from the rated
  speed and voltage)
- motor heating per motor: dT/dt = (P_loss - (T - T_air) / R_th) / C, with P_loss = R (tau / K)^2
  (least squares on the temperature log), so thermal_r and thermal_c
- battery: voltage against state of charge, and internal resistance from the voltage sag
  under current

    uv run python tools/real_robot/fit_from_log.py go2_walk.csv --robot go2

Joint order is Unitree's: FR, FL, RR, RL x (hip, thigh, calf). Untested on real logs so far.
"""

import argparse
import csv

import numpy as np

from robo_dog_football import realism

PARTS = ("hip", "thigh", "calf")


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--robot", required=True, choices=["go2", "a2"])
    a = ap.parse_args()
    c = load(a.log)
    t = c["t"]
    dt = np.median(np.diff(t))
    n = 12
    tau = np.stack([c[f"tau{i}"] for i in range(n)], 1)
    dq = np.stack([c[f"dq{i}"] for i in range(n)], 1)
    temp = np.stack([c[f"temp{i}"] for i in range(n)], 1)
    K = np.array([realism.MOTORS[a.robot][PARTS[i % 3]].k for i in range(n)])
    p_batt = c["power_v"] * c["power_a"]
    i2 = np.sum((tau / K) ** 2, 1)
    mech = np.sum(np.clip(tau * dq, 0, None), 1)
    brake = np.sum(np.clip(tau * dq, None, 0), 1)     # negative: partly returned to the battery

    ok = np.isfinite(p_batt) & np.isfinite(i2)
    A = np.stack([np.ones(ok.sum()), i2[ok], brake[ok]], 1)
    idle, R, regen = np.linalg.lstsq(A, p_batt[ok] - mech[ok], rcond=None)[0]
    print(f"battery power: mean {np.nanmean(p_batt):.0f} W")
    print(f"fit: idle power {idle:.0f} W, winding resistance R {R:.3f} ohm "
          f"(sim now: idle {realism.BATTERIES[a.robot].idle_power:.0f} W, R {realism.MOTORS[a.robot]['hip'].resistance})")
    print(f"     braking power returned to the battery: {regen:.0%} (sim now {realism.BATTERIES[a.robot].regen_eff:.0%})")

    # heating, per motor
    t_air = np.nanmedian(c["air_temp"])
    print("motor  part    R_th (K/W)  C (J/K)   time constant")
    rths, cs = [], []
    win = max(int(30 / dt), 2)          # 30 s steps: motor temperatures are whole degrees
    for i in range(n):
        T = temp[:, i]
        if np.nanmax(T) - np.nanmin(T) < 4:
            print(f"{i:5d}  {PARTS[i % 3]:6s}  not enough heating in this log (needs a rise of 4 C or more)")
            continue
        # heat sources: copper loss (from the fitted R) and friction-like losses that grow with
        # joint speed (gearbox, bearings, driver); one unknown scale for the second
        ploss = R * (tau[:, i] / K[i]) ** 2
        fric = np.abs(dq[:, i]) + 0.05 * dq[:, i] ** 2
        nwin = len(T) // win
        Tm = T[:nwin * win].reshape(nwin, win).mean(1)
        Pm = ploss[:nwin * win].reshape(nwin, win).mean(1)
        Fm = fric[:nwin * win].reshape(nwin, win).mean(1)
        dT = np.diff(Tm) / (win * dt)
        X = np.stack([Pm[:-1], Fm[:-1], -(Tm[:-1] - t_air)], 1)
        coef = np.linalg.lstsq(X, dT, rcond=None)[0]
        if coef[0] <= 0 or coef[2] <= 0:
            print(f"{i:5d}  {PARTS[i % 3]:6s}  heating fit did not converge (log too short?)")
            continue
        C = 1 / coef[0]
        rth = coef[0] / coef[2]
        rths.append(rth)
        cs.append(C)
        print(f"{i:5d}  {PARTS[i % 3]:6s}  {rth:9.2f}  {C:8.0f}   {rth * C / 60:6.1f} min")
    if rths:
        print(f"median: thermal_r {np.median(rths):.2f} K/W, thermal_c {np.median(cs):.0f} J/K "
              f"(sim now: {realism.MOTORS[a.robot]['hip'].thermal_r}, {realism.MOTORS[a.robot]['hip'].thermal_c})")

    # battery
    v, cur, soc = c["power_v"], c["power_a"], c["soc"]
    ok = np.isfinite(v) & np.isfinite(cur)
    if np.nanstd(cur) > 0.5:
        slope = np.polyfit(cur[ok], v[ok], 1)[0]
        print(f"battery internal resistance about {-slope:.3f} ohm (sim now {realism.BATTERIES[a.robot].r_internal})")
    if np.isfinite(soc).any():
        print(f"state of charge {np.nanmax(soc):.0f}% -> {np.nanmin(soc):.0f}% over {t[-1] / 60:.1f} min")


if __name__ == "__main__":
    main()
