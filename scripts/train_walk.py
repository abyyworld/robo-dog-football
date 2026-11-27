"""Train a velocity-tracking walking policy with PPO on CPU.

    uv run --group rl python scripts/train_walk.py --robot go2 --iters 1500
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from robo_dog_football.rl.ppo import PPO
from robo_dog_football.rl.walk_env import WalkEnv

ROOT = Path(__file__).resolve().parent.parent


def export_npz(ac, path):
    """Save the actor as plain numpy arrays so the match runs without torch."""
    arrays = {"obs_mean": ac.norm.mean.cpu().numpy(), "obs_var": ac.norm.var.cpu().numpy()}
    lin = [m for m in ac.actor if isinstance(m, torch.nn.Linear)]
    for i, layer in enumerate(lin):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="go2", choices=["go2", "a2"])
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--resume", default="")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--lr", type=float, default=1e-3, help="starting learning rate")
    ap.add_argument("--max-lr", type=float, default=1e-2, help="cap for the adaptive learning rate")
    ap.add_argument("--ideal", action="store_true", help="no motor/battery/weather randomisation, noise or delay")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    env = WalkEnv(args.robot, args.envs, args.threads, args.seed, realistic=not args.ideal)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ppo = PPO(env, device=dev, lr=args.lr, max_lr=args.max_lr)
    print("device", dev, flush=True)
    out = ROOT / "policies"
    out.mkdir(exist_ok=True)
    if args.resume:
        ppo.ac.load_state_dict(torch.load(args.resume, map_location=dev))
    log = open(out / f"{args.robot}_walk{args.tag}_log.jsonl", "a")
    t0 = time.time()
    best = -1e9
    for it in range(1, args.iters + 1):
        tc = time.time()
        batch, stats = ppo.collect()
        tu = time.time()
        pl, vl, kl = ppo.update(batch)
        tcol, tupd = tu - tc, time.time() - tu
        rets = env.ep_returns[-200:]
        lens = env.ep_lengths[-200:]
        row = dict(it=it, t=round(time.time() - t0), ret=float(np.mean(rets)) if rets else 0.0,
                   len=float(np.mean(lens)) if lens else 0.0, lin_err=round(stats["lin_err"], 3),
                   fell=round(stats["fell"] * 1000, 2), std=round(ppo.ac.log_std.exp().mean().item(), 3),
                   lr=round(ppo.lr, 6), vl=round(float(vl), 4),
                   tc=round(tcol, 2), tu=round(tupd, 2))
        env.ep_returns, env.ep_lengths = rets, lens
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 10 == 0:
            print(row, flush=True)
        if it % 50 == 0 or it == args.iters:
            torch.save(ppo.ac.state_dict(), out / f"{args.robot}_walk{args.tag}.pt")
            export_npz(ppo.ac, out / f"{args.robot}_walk{args.tag}.npz")
            if it % 100 == 0:
                torch.save(ppo.ac.state_dict(), out / f"{args.robot}_walk{args.tag}_{it}.pt")
            if row["ret"] > best:
                best = row["ret"]


if __name__ == "__main__":
    main()
