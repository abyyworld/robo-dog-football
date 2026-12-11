"""Why a camera match goes wrong: replays one match (seed 8, 45 s, as in the README video)
and prints, per robot and per 5 s, the self-localisation error, how far its believed ball is
from the real ball, how often it has not seen the ball for over 1 s, and its distance to the ball.

    uv run --group rl python scripts/diag_match.py cnn   # learned ball detector
    uv run --group rl python scripts/diag_match.py seg   # perfect detector, for comparison
"""
import sys

import numpy as np

from robo_dog_football.match import Match
from robo_dog_football.realism import Conditions

det = sys.argv[1] if len(sys.argv) > 1 else "cnn"
m = Match("go2", "a2", 8, "rl", ("rl", "scripted"), cond=Conditions(air_temp=14, wind=(2, 0)),
          vision="camera", detector=det)
rows, t, orig = [], [0.0], m.step_control


def step_control(dt):
    orig(dt)
    t[0] += dt
    ball = m.ball()[0][:2]
    for i in range(2):
        x, y, yaw = m.robots[i].pose()
        lp = m.loc.pose(i)
        rows.append((t[0], i, np.hypot(lp[0] - x, lp[1] - y), abs((lp[2] - yaw + np.pi) % (2 * np.pi) - np.pi),
                     np.linalg.norm(m.track.pos[0, i] - ball), m.track.since[0, i], np.hypot(ball[0] - x, ball[1] - y)))


m.step_control = step_control
m.run(45)
r = np.array(rows)
print(det, "score", getattr(m, "score", None))
for i, n in ((0, "GO2 rl"), (1, "A2 scripted")):
    s = r[r[:, 1] == i]
    print(f"{n}: loc err median {np.median(s[:, 2]):.2f} m, 90% {np.percentile(s[:, 2], 90):.2f}, max {s[:, 2].max():.2f} | "
          f"heading 90% {np.degrees(np.percentile(s[:, 3], 90)):.0f} deg | believed ball off by median "
          f"{np.median(s[:, 4]):.2f} m, 90% {np.percentile(s[:, 4], 90):.2f} | ball unseen over 1 s {np.mean(s[:, 5] > 1):.0%} | "
          f"distance to ball median {np.median(s[:, 6]):.2f} m")
    for k in range(0, 45, 5):
        w = s[(s[:, 0] >= k) & (s[:, 0] < k + 5)]
        print(f"  {k:2d}-{k + 5:2d} s  loc {w[:, 2].mean():.2f}  ball off {w[:, 4].mean():.2f}  "
              f"unseen {np.mean(w[:, 5] > 1):.0%}  distance {w[:, 6].mean():.2f}")
