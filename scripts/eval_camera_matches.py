"""Matches in the full match loop with rendered head cameras and the camera ball detector:
RL player against the hand-written player (which plays under the same camera limits).
Slower than eval_player_batch.py, but this is the most realistic test.

    uv run python scripts/eval_camera_matches.py --policy policies/player.npz --matches 6 --seconds 60
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np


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
    return rl_side, gf, ga, m.falls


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
    a = ap.parse_args()
    jobs = [(a.policy, 100 + i, a.seconds, i % 2, a.vision, a.decide_hz or None, a.physics) for i in range(a.matches)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs))
    tot = np.zeros(2)
    for side, gf, ga, falls in res:
        tot += [gf, ga]
        print(f"RL player on {'Go2' if side == 0 else 'A2'}: {gf} - {ga}  (falls {falls})")
    print(f"total {int(tot[0])} - {int(tot[1])} over {a.matches * a.seconds / 60:.0f} min")


if __name__ == "__main__":
    main()
