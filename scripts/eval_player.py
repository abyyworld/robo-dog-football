"""Play full MuJoCo matches: RL player vs scripted player, swapping sides and robots.

    uv run python scripts/eval_player.py --matches 8 --seconds 60
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

from pathlib import Path

from robo_dog_football import rl_player
from robo_dog_football.match import Match


def play(args):
    seed, home, away, hp, ap, seconds, policy = args
    if policy:
        rl_player.POLICY = Path(policy)
    m = Match(home, away, seed, "rl", (hp, ap))
    m.run(seconds)
    rl_side = 0 if hp == "rl" else 1
    return (home, away, hp, ap, m.score[rl_side], m.score[1 - rl_side], m.falls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--policy", default="", help="player policy .npz (default policies/player.npz)")
    a = ap.parse_args()
    jobs = []
    for i in range(a.matches):
        home, away = ("go2", "a2") if i % 4 < 2 else ("a2", "go2")
        hp, apl = ("rl", "scripted") if i % 2 == 0 else ("scripted", "rl")
        jobs.append((i, home, away, hp, apl, a.seconds, a.policy))
    tot_for = tot_against = 0
    with ProcessPoolExecutor(max_workers=4) as ex:
        for home, away, hp, apl, gf, ga, falls in ex.map(play, jobs):
            rl_robot = home if hp == "rl" else away
            print(f"{home}({hp}) vs {away}({apl}): RL player on {rl_robot} scored {gf}, conceded {ga}, falls {falls}")
            tot_for += gf
            tot_against += ga
    print(f"total: RL player {tot_for} - {tot_against} scripted player")


if __name__ == "__main__":
    main()
