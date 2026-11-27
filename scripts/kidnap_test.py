"""Self-localisation test: accuracy in normal play, and the kidnapped robot problem.

Plays matches with localisation on (lidar + leg odometry + goal colours, localization.py).
Every --every seconds one robot is picked up and put down somewhere random on the pitch,
facing any way, without telling it (no game-controller hint). --mirror puts it on the
mirror image of where it was (same lidar view, other end of the pitch). For each kidnap it measures how
long the robot takes to know where it is again (position within 0.3 m and heading within
0.3 rad, held for 1 s), and whether it settled on the mirror-image pose (the pitch looks the
same turned round; only the goal colours tell the ends apart).

    uv run python scripts/kidnap_test.py --matches 10 --seconds 120
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OK_POS, OK_YAW, HOLD = 0.3, 0.3, 1.0


def one(a):
    seed, seconds, every, vision, mirror = a
    from robo_dog_football import scene
    from robo_dog_football.match import Match
    rng = np.random.default_rng(1000 + seed)
    m = Match("go2", "a2", seed, "rl", ("scripted", "scripted"), vision=vision)
    loc = m.loc
    kidnaps = []          # (robot, time)
    t_next = every
    while m.time < seconds:
        m.run(0.5)
        if m.time >= t_next and m.pause <= 0 and m.time + every <= seconds:
            r = int(rng.integers(2))
            L, W = scene.HALF_LENGTH - 0.5, scene.HALF_WIDTH - 0.5
            if mirror:
                # the hardest case: the same view turned round (lidar alone cannot tell)
                x, y, yaw = m.robots[r].pose()
                m.robots[r].reset(-x, -y, yaw + np.pi)
            else:
                m.robots[r].reset(rng.uniform(-L, L), rng.uniform(-W, W), rng.uniform(-np.pi, np.pi))
            kidnaps.append((r, m.time))
            t_next += every
    st = np.array(loc.stats)                   # time, robot, pos err, yaw err, opp err
    out = {"seed": seed, "kidnaps": [], "normal": []}
    for r, t0 in kidnaps:
        s = st[(st[:, 1] == r) & (st[:, 0] >= t0) & (st[:, 0] < t0 + every)]
        if len(s) == 0:
            continue
        ok = (s[:, 2] < OK_POS) & (s[:, 3] < OK_YAW)
        rec = None
        for i in range(len(s)):
            j = s[:, 0] <= s[i, 0] + HOLD
            if ok[i] and ok[i:][: int(j[i:].sum())].all() and s[i, 0] + HOLD <= s[-1, 0]:
                rec = float(s[i, 0] - t0)
                break
        # settled on the mirror image: about the right distance from the centre, heading off by pi
        tail = s[s[:, 0] > s[-1, 0] - 1.0]
        mirror = bool(rec is None and len(tail) and np.median(tail[:, 3]) > 2.6)
        out["kidnaps"].append({"robot": r, "recover_s": rec, "mirror": mirror})
    # normal play: from 3 s after kickoff, outside the 10 s after a kidnap
    mask = st[:, 0] > 3
    for r, t0 in kidnaps:
        mask &= ~((st[:, 0] >= t0) & (st[:, 0] < t0 + every))
    for r in (0, 1):
        s = st[mask & (st[:, 1] == r)]
        out["normal"].append({"robot": r, "pos": s[:, 2].tolist()[::5], "yaw": s[:, 3].tolist()[::5],
                              "opp": s[:, 4].tolist()[::5]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--every", type=float, default=15.0, help="seconds between kidnaps")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--vision", default="model", choices=["camera", "model"])
    ap.add_argument("--mirror", action="store_true", help="kidnap to the mirror-image pose")
    a = ap.parse_args()
    path = ROOT / "policies" / "eval_runs" / f"kidnap_{a.vision}_{a.seconds:g}s_{a.every:g}{'_mirror' if a.mirror else ''}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                done[r["seed"]] = r
            except json.JSONDecodeError:
                pass
    todo = [s for s in range(a.matches) if s not in done]
    print(f"results: {path.relative_to(ROOT)} ({a.matches - len(todo)} of {a.matches} saved)", flush=True)
    if todo:
        with ProcessPoolExecutor(a.workers) as ex, open(path, "a") as f:
            for fut in as_completed([ex.submit(one, (s, a.seconds, a.every, a.vision, a.mirror)) for s in todo]):
                r = fut.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[r["seed"]] = r
                print(f"match seed {r['seed']} done", flush=True)
    res = [done[s] for s in range(a.matches)]
    k = [x for r in res for x in r["kidnaps"]]
    rec = np.array([x["recover_s"] for x in k if x["recover_s"] is not None])
    print(f"kidnaps: {len(k)}; recovered within {a.every - HOLD:g} s: {len(rec)} ({len(rec) / max(1, len(k)):.0%}), "
          f"median {np.median(rec) if len(rec) else float('nan'):.1f} s, 90% {np.percentile(rec, 90) if len(rec) else float('nan'):.1f} s; "
          f"stuck on the mirror image: {sum(x['mirror'] for x in k)}")
    for r, name in ((0, "Go2"), (1, "A2")):
        pos = np.concatenate([np.array(x["normal"][r]["pos"]) for x in res])
        yaw = np.concatenate([np.array(x["normal"][r]["yaw"]) for x in res])
        opp = np.concatenate([np.array(x["normal"][r]["opp"]) for x in res])
        print(f"{name} normal play: position error median {np.median(pos) * 100:.0f} cm, 90% {np.percentile(pos, 90) * 100:.0f} cm; "
              f"heading median {np.degrees(np.median(yaw)):.1f} deg, 90% {np.degrees(np.percentile(yaw, 90)):.1f} deg; "
              f"opponent median {np.median(opp) * 100:.0f} cm, 90% {np.percentile(opp, 90) * 100:.0f} cm; "
              f"lost (over 1 m off) {np.mean(pos > 1.0):.1%}")


if __name__ == "__main__":
    main()
