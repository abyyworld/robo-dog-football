"""Large-sample evaluation in the batched full-physics match: player policy vs hand-written.

Half the matches have the policy on the Go2, half on the A2.
    uv run python scripts/eval_player_batch.py --policy policies/player.npz --minutes 60
"""

import argparse

import numpy as np

from robo_dog_football.rl.match_env import BatchMLP, MatchEnv
from robo_dog_football.rl.soccer2d import scripted_actions


def evaluate(policy_path, n=256, steps=600, seed=7, opponent=None, realistic=True):
    """Returns goals for/against per robot the policy plays, falls, and sim minutes."""
    env = MatchEnv(n, 8, seed, realistic=realistic)
    pol = BatchMLP(policy_path)
    opp = BatchMLP(opponent) if opponent else None
    side = (np.arange(n) % 2)                 # policy plays home (Go2) in even envs, away (A2) in odd
    modes = np.zeros((n, 2), bool)
    gf = np.zeros(2)
    ga = np.zeros(2)
    falls = np.zeros(2)
    for _ in range(steps):
        o0, o1 = env.player_obs(0), env.player_obs(1)
        mine0 = np.clip(pol(o0), -1, 1)
        mine1 = np.clip(pol(o1), -1, 1)
        if opp is None:
            v = env.as_soccer2d()
            s0, s1 = modes[:, 0].copy(), modes[:, 1].copy()
            sc0, sc1 = scripted_actions(v, 0, s0), scripted_actions(v, 1, s1)
            modes[:, 0], modes[:, 1] = s0, s1
        else:
            sc0, sc1 = np.clip(opp(o0), -1, 1), np.clip(opp(o1), -1, 1)
        a0 = np.where((side == 0)[:, None], mine0, sc0)
        a1 = np.where((side == 1)[:, None], mine1, sc1)
        _, done, info = env.step(a0, a1)
        g = info["goal"]
        for s in (0, 1):
            m = side == s
            mine = g[m] * (1 if s == 0 else -1)
            gf[s] += (mine > 0).sum()
            ga[s] += (mine < 0).sum()
            falls[s] += info["fell"][m, s].sum()
        idx = np.nonzero(done)[0]
        env.reset(idx)
        modes[idx] = False
    minutes = n * steps * 0.1 / 60 / 2      # per robot assignment
    return gf, ga, falls, minutes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="policies/player.npz")
    ap.add_argument("--opponent", default="", help="another policy .npz instead of the hand-written player")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ideal", action="store_true", help="no noise, delays or weather variation")
    a = ap.parse_args()
    gf, ga, falls, minutes = evaluate(a.policy, steps=a.steps, seed=a.seed, opponent=a.opponent or None,
                                      realistic=not a.ideal)
    for s, name in ((0, "Go2"), (1, "A2")):
        print(f"policy on {name}: {int(gf[s])} - {int(ga[s])} over {minutes:.0f} min, "
              f"policy-robot falls/min {falls[s] / minutes:.2f}")
    print(f"total: {int(gf.sum())} - {int(ga.sum())}  goal share {gf.sum() / max(1, gf.sum() + ga.sum()):.2f}")


if __name__ == "__main__":
    main()
