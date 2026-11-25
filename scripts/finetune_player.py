"""Fine-tune the self-play player in the batched full-physics match (RL walkers in the loop).

Starts from policies/<init>.pt (trained in the 2D sim). Opponents: the hand-written player and
a frozen copy of the starting policy. Saves policies/player_ft<tag>.npz and a copy every 25
iterations, so the best one can be picked by evaluation.

    uv run --group rl python scripts/finetune_player.py --iters 250
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from robo_dog_football.rl.match_env import BatchMLP, MatchEnv
from robo_dog_football.rl.ppo import PPO
from robo_dog_football.rl.soccer2d import ACT_DIM, OBS_DIM, scripted_actions

ROOT = Path(__file__).resolve().parent.parent


class FineTune:
    obs_dim, act_dim = OBS_DIM, ACT_DIM

    def __init__(self, n, seed=0, p_scripted=0.5, frozen="player_2d.npz", realistic=True):
        self.env = MatchEnv(n, 8, seed, realistic=realistic)
        self.n = n
        self.rng = np.random.default_rng(seed + 1)
        self.p_scripted = p_scripted
        self.frozen = BatchMLP(ROOT / "policies" / frozen)
        self.side = np.zeros(n, dtype=int)
        self.scripted = np.zeros(n, dtype=bool)
        self.modes = np.zeros((n, 2), dtype=bool)
        self.ep_ret = np.zeros(n)
        self.ep_returns, self.ep_lengths, self.results = [], [], []
        self._assign(np.arange(n))

    def _assign(self, idx):
        self.side[idx] = self.rng.integers(0, 2, len(idx))
        self.scripted[idx] = self.rng.random(len(idx)) < self.p_scripted
        self.modes[idx] = False

    def observe(self):
        o0, o1 = self.env.player_obs(0), self.env.player_obs(1)
        return np.where((self.side == 0)[:, None], o0, o1)

    def step(self, action):
        e = self.env
        o0, o1 = e.player_obs(0), e.player_obs(1)
        opp_side = 1 - self.side
        opp_obs = np.where((opp_side == 0)[:, None], o0, o1)
        opp = np.clip(self.frozen(opp_obs), -1, 1)
        v = e.as_soccer2d()
        for s in (0, 1):
            m = self.scripted & (opp_side == s)
            if m.any():
                mode = self.modes[:, s].copy()
                a = scripted_actions(v, s, mode)
                self.modes[m, s] = mode[m]
                opp[m] = a[m]
        a0 = np.where((self.side == 0)[:, None], action, opp)
        a1 = np.where((self.side == 1)[:, None], action, opp)
        rew, done, info = e.step(a0, a1)
        r = rew[np.arange(self.n), self.side]
        self.ep_ret += r
        g = info["goal"]
        didx = np.nonzero(done)[0]
        if len(didx):
            mine = np.where(self.side[didx] == 0, g[didx], -g[didx])
            self.results.extend(zip(self.scripted[didx].tolist(), mine.tolist()))
            self.ep_returns.extend(self.ep_ret[didx].tolist())
            self.ep_lengths.extend(e.steps[didx].tolist())
            self.ep_ret[didx] = 0
            e.reset(didx)
            self._assign(didx)
        fell = info["fell"][np.arange(self.n), self.side]
        return self.observe(), r.astype(np.float32), done, {"timeout": info["timeout"], "fell": fell}


def export_npz(ac, path):
    arrays = {"obs_mean": ac.norm.mean.cpu().numpy(), "obs_var": ac.norm.var.cpu().numpy()}
    lin = [m for m in ac.actor if isinstance(m, torch.nn.Linear)]
    for i, layer in enumerate(lin):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="player_2d", help="starting policy in policies/ (.pt and .npz)")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--ideal", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    ft = FineTune(args.envs, args.seed, frozen=f"{args.init}.npz", realistic=not args.ideal)
    ppo = PPO(ft, horizon=32, ent_coef=0.0, gamma=0.99, lr=1e-4, max_lr=3e-4)
    ppo.ac.load_state_dict(torch.load(ROOT / "policies" / f"{args.init}.pt"))
    # the critic was trained on the 2D sim: let it catch up before moving the policy
    for g in ppo.opt.param_groups:
        g["lr"] = 1e-4
    out = ROOT / "policies"
    log = open(out / f"player_ft{args.tag}_log.jsonl", "a")
    t0 = time.time()
    for it in range(1, args.iters + 1):
        batch, stats = ppo.collect()
        if it <= 10:
            ppo.ac.actor.requires_grad_(False)
            ppo.ac.log_std.requires_grad_(False)
        else:
            ppo.ac.actor.requires_grad_(True)
            ppo.ac.log_std.requires_grad_(True)
        ppo.update(batch)
        res = ft.results[-3000:]
        ft.results = res
        row = dict(it=it, t=round(time.time() - t0), fell=round(stats["fell"], 4))
        for name, flag in (("vs_scripted", True), ("vs_frozen", False)):
            r = np.array([x for s, x in res if s == flag])
            if len(r):
                row[name] = [round(float((r > 0).mean()), 3), round(float((r < 0).mean()), 3)]
        rets = ft.ep_returns[-1000:]
        ft.ep_returns, ft.ep_lengths = rets, ft.ep_lengths[-1000:]
        row["ret"] = round(float(np.mean(rets)), 3) if rets else 0.0
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 5 == 0:
            print(row, flush=True)
        if it % 25 == 0 or it == args.iters:
            torch.save(ppo.ac.state_dict(), out / f"player_ft{args.tag}.pt")
            export_npz(ppo.ac, out / f"player_ft{args.tag}.npz")
            export_npz(ppo.ac, out / f"player_ft{args.tag}_{it}.npz")


if __name__ == "__main__":
    main()
