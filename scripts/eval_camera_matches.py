"""Matches in the full match loop with rendered head cameras and the camera ball detector:
RL player against the hand-written player (which plays under the same camera limits).
Slower than eval_player_batch.py, but this is the most realistic test.

    uv run python scripts/eval_camera_matches.py --policy policies/player.npz --matches 6 --seconds 60

Each match is saved as soon as it ends (one JSON line in policies/eval_runs/), so a run that
is stopped or paused loses at most the matches still in progress. Running the same command
again skips the matches already saved. The file name includes a hash of the policy weights,
so results of a retrained policy are never mixed with old ones. --fresh starts over.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def one(args):
    policy, seed, seconds, rl_side, vision, hz, physics = args
    from robo_dog_football import rl_player
    from robo_dog_football.match import Match
    rl_player.POLICY = policy
    if policy == "scripted":          # baseline: hand-written against hand-written
        players = ("scripted", "scripted")
    else:
        players = ("rl", "scripted") if rl_side == 0 else ("scripted", "rl")
    m = Match("go2", "a2", seed, "rl", players, vision=vision, decide_hz=hz, physics=physics)
    m.run(seconds)
    gf, ga = m.score[rl_side], m.score[1 - rl_side]
    return {"seed": seed, "rl_side": rl_side, "gf": gf, "ga": ga, "falls": m.falls}


def results_path(a):
    if a.policy == "scripted":
        tag = "scripted"
    else:
        h = hashlib.sha1(Path(a.policy).read_bytes()).hexdigest()[:10]
        tag = f"{Path(a.policy).stem}-{h}"
    hz = f"_hz{a.decide_hz:g}" if a.decide_hz else ""
    return ROOT / "policies" / "eval_runs" / f"{tag}_{a.vision}_{a.physics}{hz}_{a.seconds:g}s.jsonl"


def load(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                  # a line cut off mid-write
            done[r["seed"]] = r
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="policies/player.npz",
                    help='"scripted" plays the hand-written player on both robots (baseline)')
    ap.add_argument("--matches", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--vision", default="camera", choices=["camera", "model"])
    ap.add_argument("--physics", default="fine", choices=["fine", "train"],
                    help='"train": the training env\'s 4 ms steps and motor-driver PD')
    ap.add_argument("--decide-hz", type=float, default=0, help="hand-written player decision rate (0: 50 Hz)")
    ap.add_argument("--results", default="", help="results file (default: policies/eval_runs/<run>.jsonl)")
    ap.add_argument("--fresh", action="store_true", help="ignore saved results and start over")
    a = ap.parse_args()

    path = Path(a.results) if a.results else results_path(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    if a.fresh and path.exists():
        path.unlink()
    done = load(path)
    seeds = [100 + i for i in range(a.matches)]
    todo = [s for s in seeds if s not in done]
    print(f"results: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}"
          f"  ({len(seeds) - len(todo)} of {len(seeds)} matches already saved)", flush=True)

    if todo:
        jobs = [(a.policy, s, a.seconds, (s - 100) % 2, a.vision, a.decide_hz or None, a.physics) for s in todo]
        with ProcessPoolExecutor(a.workers) as ex, open(path, "a") as f:
            futs = [ex.submit(one, j) for j in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[r["seed"]] = r
                print(f"match {len([s for s in seeds if s in done])}/{len(seeds)} (seed {r['seed']}): "
                      f"RL on {'Go2' if r['rl_side'] == 0 else 'A2'} {r['gf']} - {r['ga']}", flush=True)

    res = [done[s] for s in seeds]
    tot = {0: [0, 0, 0], 1: [0, 0, 0]}
    for r in res:
        t = tot[r["rl_side"]]
        t[0] += r["gf"]
        t[1] += r["ga"]
        t[2] += r["falls"]
    for side, name in ((0, "Go2"), (1, "A2")):
        gf, ga, falls = tot[side]
        print(f"RL player on {name}: {gf} - {ga}  (falls {falls})")
    gf, ga = tot[0][0] + tot[1][0], tot[0][1] + tot[1][1]
    print(f"total {gf} - {ga} over {len(seeds) * a.seconds / 60:g} min")


if __name__ == "__main__":
    main()
