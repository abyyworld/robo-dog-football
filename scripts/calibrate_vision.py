"""Fits the fast vision model used in training (realism.VISION) to the rendered-camera ball
detector (vision.py), so the trained players expect the errors the camera really makes.

Runs matches with the camera detector and measures, by distance: how often the ball is
detected when it is in the camera's view, and the position error of the detections.

    uv run python scripts/calibrate_vision.py --seconds 120
"""

import argparse

import numpy as np

from robo_dog_football.match import Match
from robo_dog_football.realism import VISION, ball_visible

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=120)
ap.add_argument("--seeds", type=int, default=3)
a = ap.parse_args()

errs, views = [], []
for seed in range(a.seeds):
    m = Match("go2", "a2", seed, "rl", ("rl", "scripted"), vision="camera")
    cam = m.camera
    orig = cam._detect

    def detect(r, true_ball, m=m, orig=orig):
        # was the ball in view by the fast model's rule, and did the camera detect it?
        robots = [rb.pose() for rb in m.robots]
        own, opp = np.array(robots[r]), np.array(robots[1 - r])
        kind_o = 0 if m.kinds[1 - r] == "go2" else 1
        kind_s = 0 if m.kinds[r] == "go2" else 1
        vis, dist = ball_visible(own[None, :2], own[None, 2], true_ball[None, :2], opp[None, :2],
                                 np.array([VISION.body_r[kind_o]]), VISION.blind[kind_s])
        p = orig(r, true_ball)
        views.append((float(dist[0]), bool(vis[0]), p is not None))
        return p
    cam._detect = detect
    m.run(a.seconds / a.seeds)
    errs += [(d, e) for _, d, e in cam.stats]

errs, views = np.array(errs), np.array(views)
print("distance   in view (model)  detected when in view   median error   90% error")
bins = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 8)]
centres, sigmas = [], []
for lo, hi in bins:
    v = views[(views[:, 0] >= lo) & (views[:, 0] < hi)]
    e = errs[(errs[:, 0] >= lo) & (errs[:, 0] < hi), 1] if len(errs) else np.array([])
    inview = v[:, 1].astype(bool) if len(v) else np.array([], bool)
    det = v[inview, 2].mean() if inview.any() else float("nan")
    med = np.median(e) if len(e) else float("nan")
    p90 = np.percentile(e, 90) if len(e) else float("nan")
    print(f"{lo}-{hi} m     {inview.mean() if len(v) else float('nan'):5.2f}           {det:5.2f}"
          f"                {med * 100:6.1f} cm      {p90 * 100:6.1f} cm   (n={len(e)})")
    if len(e) >= 10:
        centres.append((lo + hi) / 2)
        sigmas.append(med / 1.177)        # per-axis sigma from the median of a 2D error
# fit sigma = s0 + s2 d^2
A = np.stack([np.ones(len(centres)), np.array(centres) ** 2], 1)
s0, s2 = np.linalg.lstsq(A, np.array(sigmas), rcond=None)[0]
print(f"fit: per-axis error = {max(s0, 0.005):.3f} m + {s2:.4f} m x distance^2")
false_neg = views[views[:, 1].astype(bool), 2].mean()
print(f"overall: detected in {false_neg:.0%} of frames where the model says the ball is in view")
