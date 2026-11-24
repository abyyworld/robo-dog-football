"""Compact PPO for batched environments (actor-critic MLPs, GAE, adaptive learning rate)."""

import numpy as np
import torch
import torch.nn as nn


def mlp(sizes, out, act=nn.ELU):
    layers, d = [], sizes[0]
    for h in sizes[1:]:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 128, 64), init_std=1.0):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp((obs_dim, *hidden), act_dim)
        self.critic = mlp((obs_dim, *hidden), 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def dist(self, obs_n):
        mu = self.actor(obs_n)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs_n):
        return self.critic(obs_n).squeeze(-1)


class PPO:
    def __init__(self, env, lr=1e-3, gamma=0.99, lam=0.95, clip=0.2, epochs=5, minibatches=4,
                 horizon=24, ent_coef=0.005, vf_coef=1.0, desired_kl=0.01, max_grad=1.0,
                 device="cpu", init_std=0.6, max_lr=1e-2):
        self.env = env
        self.dev = torch.device(device)
        self.ac = ActorCritic(env.obs_dim, env.act_dim, init_std=init_std).to(self.dev)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=lr)
        self.lr = lr
        self.max_lr = max_lr
        self.__dict__.update(gamma=gamma, lam=lam, clip=clip, epochs=epochs, mb=minibatches,
                             horizon=horizon, ent=ent_coef, vf=vf_coef, kl_target=desired_kl,
                             max_grad=max_grad)
        self.obs = torch.from_numpy(env.observe()).to(self.dev)

    def collect(self):
        n, T = self.env.n, self.horizon
        z = dict(device=self.dev)
        obs_buf = torch.zeros(T, n, self.env.obs_dim, **z)
        act_buf = torch.zeros(T, n, self.env.act_dim, **z)
        logp_buf, rew_buf, done_buf, val_buf = (torch.zeros(T, n, **z) for _ in range(4))
        mu_buf = torch.zeros(T, n, self.env.act_dim, **z)
        stats = {"lin_err": 0.0, "fell": 0.0}
        with torch.no_grad():
            for t in range(T):
                self.ac.norm.update(self.obs)
                on = self.ac.norm(self.obs)
                d = self.ac.dist(on)
                a = d.sample()
                v = self.ac.value(on)
                obs, r, done, info = self.env.step(a.cpu().numpy().astype(np.float64))
                r = torch.from_numpy(r).to(self.dev)
                # bootstrap through time-outs (they are not real terminations)
                fell = info.get("fell", np.zeros_like(info["timeout"]))
                to = torch.from_numpy(info["timeout"] & ~fell).float().to(self.dev)
                r = r + self.gamma * v * to
                obs_buf[t], act_buf[t], logp_buf[t] = self.obs, a, d.log_prob(a).sum(-1)
                mu_buf[t] = d.mean
                rew_buf[t], done_buf[t], val_buf[t] = r, torch.from_numpy(done).float().to(self.dev), v
                self.obs = torch.from_numpy(obs).to(self.dev)
                if "lin_err" in info:
                    stats["lin_err"] += float(np.sqrt(info["lin_err"]).mean()) / T
                stats["fell"] += float(fell.mean()) / T
            last_v = self.ac.value(self.ac.norm(self.obs))
        adv = torch.zeros(T, n, **z)
        gae = torch.zeros(n, **z)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else val_buf[t + 1]
            delta = rew_buf[t] + self.gamma * nv * (1 - done_buf[t]) - val_buf[t]
            gae = delta + self.gamma * self.lam * (1 - done_buf[t]) * gae
            adv[t] = gae
        ret = adv + val_buf
        return dict(obs=obs_buf, act=act_buf, logp=logp_buf, adv=adv, ret=ret, val=val_buf,
                    mu=mu_buf), stats

    def update(self, b):
        N = b["obs"].shape[0] * b["obs"].shape[1]
        flat = {k: v.reshape(N, *v.shape[2:]) for k, v in b.items()}
        flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)
        on_all = self.ac.norm(flat["obs"])
        old_std = self.ac.log_std.exp().detach().clone()
        mbs = N // self.mb
        losses = []
        for _ in range(self.epochs):
            perm = torch.randperm(N, device=self.dev)
            for i in range(self.mb):
                idx = perm[i * mbs:(i + 1) * mbs]
                on = on_all[idx]
                d = self.ac.dist(on)
                logp = d.log_prob(flat["act"][idx]).sum(-1)
                with torch.no_grad():
                    std = self.ac.log_std.exp()
                    kl = (torch.log(std / old_std) + (old_std ** 2 + (flat["mu"][idx] - d.mean) ** 2)
                          / (2 * std ** 2) - 0.5).sum(-1).mean()
                if kl > self.kl_target * 2:
                    self.lr = max(1e-5, self.lr / 1.5)
                elif kl < self.kl_target / 2:
                    self.lr = min(self.max_lr, self.lr * 1.5)
                for g in self.opt.param_groups:
                    g["lr"] = self.lr
                ratio = torch.exp(logp - flat["logp"][idx])
                a = flat["adv"][idx]
                pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a).mean()
                v = self.ac.value(on)
                v_old = flat["val"][idx]
                v_clip = v_old + torch.clamp(v - v_old, -self.clip, self.clip)
                ret = flat["ret"][idx]
                vl = torch.max((v - ret) ** 2, (v_clip - ret) ** 2).mean()
                loss = pl + self.vf * vl - self.ent * d.entropy().sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad)
                self.opt.step()
                losses.append((pl.item(), vl.item(), kl.item()))
        return np.mean(losses, 0)
