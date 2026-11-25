"""Self-play PPO for the football player, in the fast 2D sim.

The learner controls one robot in each of 4096 parallel matches. Its opponent is the
hand-written player, a frozen past version of itself (a pool), or its current self.
Robot types (Go2 or A2) and sides are random per match, so one policy plays both robots.

    uv run --group rl python scripts/train_player.py --iters 300
"""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from robo_dog_football.rl.ppo import PPO
from robo_dog_football.rl.soccer2d import ACT_DIM, OBS_DIM, Soccer2D, scripted_actions

ROOT = Path(__file__).resolve().parent.parent
OPP_SCRIPTED, OPP_POOL, OPP_SELF = 0, 1, 2


class SelfPlay:
    obs_dim, act_dim = OBS_DIM, ACT_DIM

    def __init__(self, n, seed=0, p_scripted=0.3, p_pool=0.4, realistic=True):
        self.env = Soccer2D(n, seed, realistic)
        self.n = n
        self.rng = np.random.default_rng(seed + 1)
        self.p = (p_scripted, p_pool)
        self.side = np.zeros(n, dtype=int)
        self.opp = np.zeros(n, dtype=int)
        self.mode = np.zeros((n, 2), dtype=bool)
        self.ep_ret = np.zeros(n)
        self.ep_returns, self.ep_lengths = [], []
        self.results = []           # (opponent type, +1 win / 0 draw / -1 loss)
        self.current = None         # ActorCritic used for OPP_SELF
        self.pool_policy = None     # ActorCritic used for OPP_POOL
        self._assign(np.arange(n))

    def _assign(self, idx):
        k = len(idx)
        self.side[idx] = self.rng.integers(0, 2, k)
        r = self.rng.random(k)
        self.opp[idx] = np.where(r < self.p[0], OPP_SCRIPTED, np.where(r < self.p[0] + self.p[1], OPP_POOL, OPP_SELF))
        if self.pool_policy is None:
            self.opp[idx] = np.where(self.opp[idx] == OPP_POOL, OPP_SCRIPTED, self.opp[idx])
        self.mode[idx] = False

    def _pick(self, o0, o1, sides):
        return np.where((sides == 0)[:, None], o0, o1)

    def observe(self):
        return self._pick(self.env.observe(0), self.env.observe(1), self.side)

    @torch.no_grad()
    def _policy_act(self, ac, obs):
        dev = next(ac.parameters()).device
        x = torch.from_numpy(obs).to(dev)
        return ac.actor(ac.norm(x)).cpu().numpy()

    def step(self, action):
        e = self.env
        o0, o1 = e.observe(0), e.observe(1)
        opp_side = 1 - self.side
        opp_obs = self._pick(o0, o1, opp_side)
        opp_act = np.zeros((self.n, 3))
        for side in (0, 1):
            m = (self.opp == OPP_SCRIPTED) & (opp_side == side)
            if m.any():
                mode = self.mode[:, side].copy()
                a = scripted_actions(e, side, mode)
                self.mode[m, side] = mode[m]
                opp_act[m] = a[m]
        for kind, pol in ((OPP_POOL, self.pool_policy), (OPP_SELF, self.current)):
            m = self.opp == kind
            if m.any() and pol is not None:
                opp_act[m] = self._policy_act(pol, opp_obs[m])
        a0 = np.where((self.side == 0)[:, None], action, opp_act)
        a1 = np.where((self.side == 1)[:, None], action, opp_act)
        rew, done, info = e.step(a0, a1)
        r = rew[np.arange(self.n), self.side]
        self.ep_ret += r
        g = info["goal"]
        didx = np.nonzero(done)[0]
        if len(didx):
            mine = np.where(self.side[didx] == 0, g[didx], -g[didx])
            self.results.extend(zip(self.opp[didx].tolist(), mine.tolist()))
            self.ep_returns.extend(self.ep_ret[didx].tolist())
            self.ep_lengths.extend(e.steps[didx].tolist())
            self.ep_ret[didx] = 0
            e.reset(didx)
            self._assign(didx)
        return self.observe(), r.astype(np.float32), done, {"timeout": info["timeout"]}


def export_npz(ac, path):
    arrays = {"obs_mean": ac.norm.mean.cpu().numpy(), "obs_var": ac.norm.var.cpu().numpy()}
    lin = [m for m in ac.actor if isinstance(m, torch.nn.Linear)]
    for i, layer in enumerate(lin):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(path, **arrays)


def behaviour_clone(ac, n_env=4096, steps=600, epochs=30, seed=123):
    """Pretrain the actor to imitate the hand-written player (both sides, both robots)."""
    env = Soccer2D(n_env, seed)
    modes = np.zeros((n_env, 2), dtype=bool)
    obs_l, act_l = [], []
    rng = np.random.default_rng(seed)
    for t in range(steps):
        acts = []
        for side in (0, 1):
            mode = modes[:, side].copy()
            a = scripted_actions(env, side, mode)
            modes[:, side] = mode
            obs_l.append(env.observe(side))
            act_l.append(a.astype(np.float32))
            # explore a bit so the data covers states off the scripted path
            acts.append(np.clip(a + rng.normal(0, 0.3, a.shape), -1, 1))
        _, done, _ = env.step(acts[0], acts[1])
        idx = np.nonzero(done)[0]
        env.reset(idx)
        modes[idx] = False
    X = torch.from_numpy(np.concatenate(obs_l))
    Y = torch.from_numpy(np.concatenate(act_l))
    ac.norm.update(X)
    opt = torch.optim.Adam(ac.actor.parameters(), lr=1e-3)
    N = len(X)
    for ep in range(epochs):
        perm = torch.randperm(N)
        tot = 0.0
        for i in range(0, N, 8192):
            j = perm[i:i + 8192]
            loss = ((ac.actor(ac.norm(X[j])) - Y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"bc epoch {ep} mse {tot / N:.4f} samples {N}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=6)
    ap.add_argument("--bc", action="store_true", help="start by imitating the hand-written player")
    ap.add_argument("--resume", default="", help="start from a saved .pt")
    ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--ideal", action="store_true", help="no camera delay/noise, old ball friction range")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.torch_threads)

    sp = SelfPlay(args.envs, args.seed, realistic=not args.ideal)
    ppo = PPO(sp, horizon=32, init_std=0.3, ent_coef=0.001, gamma=0.99, lr=3e-4, max_lr=1e-3)
    if args.resume:
        ppo.ac.load_state_dict(torch.load(args.resume))
    if args.bc:
        behaviour_clone(ppo.ac)
        export_npz(ppo.ac, ROOT / "policies" / "player_bc.npz")
    out = ROOT / "policies"
    out.mkdir(exist_ok=True)
    log = open(out / f"player{args.tag}_log.jsonl", "a")
    pool = []
    t0 = time.time()
    for it in range(1, args.iters + 1):
        sp.current = copy.deepcopy(ppo.ac).eval()
        if pool:
            sp.pool_policy = random.choice(pool)
        batch, _ = ppo.collect()
        _, vl, kl = ppo.update(batch)
        res = sp.results[-6000:]
        sp.results = res
        stat = {}
        for name, k in (("scripted", OPP_SCRIPTED), ("pool", OPP_POOL), ("self", OPP_SELF)):
            r = [x for o, x in res if o == k]
            if r:
                r = np.array(r)
                stat[name] = [round(float((r > 0).mean()), 3), round(float((r < 0).mean()), 3)]
        rets = sp.ep_returns[-2000:]
        sp.ep_returns, sp.ep_lengths = rets, sp.ep_lengths[-2000:]
        row = dict(it=it, t=round(time.time() - t0), ret=round(float(np.mean(rets)), 3) if rets else 0,
                   win_loss=stat, std=round(ppo.ac.log_std.exp().mean().item(), 3), lr=round(ppo.lr, 6))
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 5 == 0:
            print(row, flush=True)
        if it % 20 == 0:
            pool.append(copy.deepcopy(ppo.ac).eval())
            pool = pool[-20:]
            torch.save(ppo.ac.state_dict(), out / f"player_2d{args.tag}.pt")
            export_npz(ppo.ac, out / f"player_2d{args.tag}.npz")
    torch.save(ppo.ac.state_dict(), out / f"player_2d{args.tag}.pt")
    export_npz(ppo.ac, out / f"player_2d{args.tag}.npz")


if __name__ == "__main__":
    main()
