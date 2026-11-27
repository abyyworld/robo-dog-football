"""Fits the fast localisation model used in training (realism.LOCALISATION) to the full
self-localisation (localization.py: lidar, leg odometry, particle filter, goal colours) and
the lidar opponent tracker, in normal matches (RL player against the hand-written one).

    uv run python scripts/calibrate_localization.py --matches 10 --seconds 90
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def one(a):
    seed, seconds = a
    from robo_dog_football.match import Match
    m = Match("go2", "a2", 500 + seed, "rl", ("rl", "scripted") if seed % 2 == 0 else ("scripted", "rl"),
              vision="model")
    m.run(seconds)
    return np.array(m.loc.stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        st = np.concatenate(list(ex.map(one, [(i, a.seconds) for i in range(a.matches)])))
    st = st[st[:, 0] > 2.0]            # after the first kickoff settles
    st[:, 9] = (st[:, 9] + np.pi) % (2 * np.pi) - np.pi
    for r, name in ((0, "go2"), (1, "a2")):
        s = st[st[:, 1] == r]
        lost = s[:, 2] > 0.5
        ok = s[~lost]
        # lost episodes: runs of consecutive lost scans
        runs, cur = [], 0
        for v in lost:
            if v:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        dur = 0.1 * np.mean(runs) if runs else 0.0
        rate = len(runs) / (len(s) * 0.1)
        opp_ok = s[:, 4] < 1.5
        print(f"{name}: own position sd per axis {np.std(ok[:, 7]):.3f} / {np.std(ok[:, 8]):.3f} m, "
              f"heading sd {np.std(ok[:, 9]):.4f} rad; lost (over 0.5 m) {lost.mean():.1%} of the time, "
              f"{rate * 60:.2f} times per minute, {dur:.2f} s each")
        print(f"     sees the other robot: position error median {np.median(s[:, 4]):.3f} m "
              f"(per-axis sd {np.median(s[opp_ok, 4]) / 1.177:.3f}), heading error median "
              f"{np.median(s[:, 5]):.2f} rad, 90% {np.percentile(s[:, 5], 90):.2f}; "
              f"velocity error median {np.median(s[:, 6]):.2f} m/s")


if __name__ == "__main__":
    main()
