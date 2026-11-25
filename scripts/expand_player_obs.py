"""Widen a trained player's input from 28 to 30 numbers (adds "ball seen now" and "time since
the ball was last seen"). The new inputs start with zero weight, so the widened policy acts
exactly like the old one until training teaches it to use them.

    uv run --group rl python scripts/expand_player_obs.py policies/player_2d_real.pt policies/player_2d_vis.pt
"""

import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
sd = torch.load(src)
old = sd["norm.mean"].shape[0]
extra = 2
sd["norm.mean"] = torch.cat([sd["norm.mean"], torch.tensor([1.0, 0.0])])
sd["norm.var"] = torch.cat([sd["norm.var"], torch.tensor([0.25, 0.05])])
for net in ("actor", "critic"):
    w = sd[f"{net}.0.weight"]
    sd[f"{net}.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], extra)], 1)
torch.save(sd, dst)
print(f"{src}: {old} -> {old + extra} inputs, saved {dst}")
