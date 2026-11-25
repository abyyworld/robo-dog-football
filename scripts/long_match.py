"""A long match to see battery drain, motor heat and thermal derating build up.

Prints, every minute: score, battery charge, average power and the hottest motor per robot.

    uv run python scripts/long_match.py --minutes 10 --temp 30
"""

import argparse

from robo_dog_football import realism
from robo_dog_football.match import NAMES, Match
from robo_dog_football.realism import Conditions

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--temp", type=float, default=20.0)
ap.add_argument("--surface", default="turf", choices=list(realism.SURFACES))
ap.add_argument("--battery", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

cond = Conditions(air_temp=a.temp, surface=a.surface, soc={"go2": a.battery, "a2": a.battery}, seed=a.seed)
m = Match("go2", "a2", a.seed, "rl", ("rl", "scripted"), cond=cond)
print(f"{a.temp:.0f} C, {a.surface}, batteries {a.battery:.0%}")
print("min  score   Go2: battery  power  hottest motor   A2: battery  power  hottest motor  falls")
e0 = [0.0, 0.0]
for minute in range(1, int(a.minutes) + 1):
    m.run(60)
    row = f"{minute:3d}  {m.score[0]} - {m.score[1]}  "
    for i, pw in enumerate(m.power):
        p = (pw.energy_wh - e0[i]) * 60
        e0[i] = pw.energy_wh
        row += f"   {pw.soc:6.1%}  {p:5.0f} W  {pw.temps(m.d).max():6.1f} C     "
    print(row + f"{m.falls}", flush=True)
for k, pw in zip(("go2", "a2"), m.power):
    print(NAMES[k], pw.summary(m.d))
