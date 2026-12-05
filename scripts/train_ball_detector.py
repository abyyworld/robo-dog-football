"""Train the ball detector (ball_detector.BallNet) on data/ball/chunk_*.npz.

Loads one chunk at a time (memory), trains on 256x256 crops (most of them around the ball),
uses the last two chunks to check it on full frames: how often it finds the ball by how big
the ball looks, how far off it is, and how often it reports a ball that is not there.
Saves policies/ball_detector_mnv3.pt (default, pretrained MobileNetV3 layers fine-tuned) or
policies/ball_detector.pt (--arch scratch) after every pass.

    uv run --group rl python scripts/train_ball_detector.py --passes 6
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from robo_dog_football.ball_detector import PRETRAINED_WEIGHTS, STRIDE, WEIGHTS, _net, to_tensor

ROOT = Path(__file__).resolve().parent.parent
CROP = 256


def targets(labels, h, w):
    """Heatmap (Gaussian around the centre cell), offset and mask, at 1/STRIDE resolution."""
    n = len(labels)
    heat = np.zeros((n, 1, h // STRIDE, w // STRIDE), np.float32)
    off = np.zeros((n, 2, h // STRIDE, w // STRIDE), np.float32)
    msk = np.zeros((n, 1, h // STRIDE, w // STRIDE), np.float32)
    yy, xx = np.mgrid[0:h // STRIDE, 0:w // STRIDE]
    for i, (u, v, npx) in enumerate(labels):
        if npx < 2 or not (0 <= u < w and 0 <= v < h):
            continue
        cu, cv = u / STRIDE - 0.5, v / STRIDE - 0.5
        sig = max(0.8, np.sqrt(npx / np.pi) / STRIDE / 2)
        heat[i, 0] = np.exp(-((xx - cu) ** 2 + (yy - cv) ** 2) / (2 * sig ** 2))
        c, r = int(round(cu)), int(round(cv))
        if 0 <= r < h // STRIDE and 0 <= c < w // STRIDE:
            heat[i, 0, r, c] = 1.0
            off[i, :, r, c] = [cu - c, cv - r]
            msk[i, 0, r, c] = 1.0
    return heat, off, msk


def focal(pred, gt):
    p = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    lp = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    ln = -(torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg).sum()
    return (lp + ln) / pos.sum().clamp(min=1)


def crops(imgs, labels, rng, k):
    h, w = imgs.shape[1:3]
    out, labs = [], []
    has = np.nonzero(labels[:, 2] >= 2)[0]
    for _ in range(k):
        if len(has) and rng.random() < 0.7:
            i = rng.choice(has)
            u, v = labels[i, :2]
            x0 = int(np.clip(u - rng.uniform(16, CROP - 16), 0, w - CROP))
            y0 = int(np.clip(v - rng.uniform(16, CROP - 16), 0, h - CROP))
        else:
            i = rng.integers(len(imgs))
            x0, y0 = rng.integers(0, w - CROP + 1), rng.integers(0, h - CROP + 1)
        img = imgs[i, y0:y0 + CROP, x0:x0 + CROP]
        u, v, npx = labels[i]
        lab = (u - x0, v - y0, npx) if npx > 0 else (-1, -1, 0)
        if rng.random() < 0.5:                      # mirror left-right
            img = img[:, ::-1]
            lab = (CROP - 1 - lab[0], lab[1], lab[2]) if lab[2] > 0 else lab
        out.append(img)
        labs.append(lab)
    return np.stack(out), np.array(labs, np.float32)


def evaluate(net, dev, files):
    from robo_dog_football.ball_detector import THRESHOLD
    net.eval()
    rows = []          # (ball pixels, found, error px, false positive)
    with torch.no_grad():
        for f in files:
            z = np.load(f)
            imgs, labels = z["imgs"], z["labels"]
            for i in range(0, len(imgs), 16):
                x = torch.stack([to_tensor(im) for im in imgs[i:i + 16]]).to(dev)
                hm, of = net(x)
                hm = torch.sigmoid(hm)[:, 0].cpu().numpy()
                of = of.cpu().numpy()
                for j in range(len(hm)):
                    r, c = divmod(int(hm[j].argmax()), hm[j].shape[1])
                    found = hm[j, r, c] >= THRESHOLD
                    u = (c + 0.5 + of[j, 0, r, c]) * STRIDE
                    v = (r + 0.5 + of[j, 1, r, c]) * STRIDE
                    lu, lv, npx = labels[i + j]
                    err = np.hypot(u - lu, v - lv) if npx > 0 else np.nan
                    rows.append((npx, found and (npx == 0 or err < 8), err, found and (npx == 0 or err >= 8)))
    net.train()
    rows = np.array(rows, float)
    width = 2 * np.sqrt(rows[:, 0] / np.pi) * 2       # ball width at the real camera's 1280 px
    print("  ball width at 1280 px   frames   found   median error px")
    for lo, hi in ((0.1, 4), (4, 8), (8, 12), (12, 24), (24, 1e9)):
        s = rows[(width >= lo) & (width < hi)]
        if len(s):
            print(f"  {lo:4.0f}-{hi:<6.0f}           {len(s):6d}   {s[:, 1].mean():5.0%}   {np.nanmedian(s[s[:, 1] > 0, 2]) if (s[:, 1] > 0).any() else float('nan'):5.1f}")
    print(f"  false detections: {rows[:, 3].mean():.1%} of frames "
          f"(ball not visible: {rows[rows[:, 0] == 0, 3].mean():.1%})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--steps", type=int, default=120, help="batches per chunk per pass")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arch", default="mnv3", choices=["mnv3", "scratch"],
                    help="mnv3: fine-tune ImageNet-pretrained MobileNetV3-small layers; scratch: BallNet")
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    out = PRETRAINED_WEIGHTS if a.arch == "mnv3" else WEIGHTS
    lr = a.lr or (1e-3 if a.arch == "mnv3" else 2e-3)
    files = sorted((ROOT / "data" / "ball").glob("chunk_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    train, val = files[:-2], files[-2:]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = _net(a.arch, pretrained=not a.resume).to(dev)
    if a.resume and out.exists():
        net.load_state_dict(torch.load(out, map_location=dev))
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    total = a.passes * len(train) * a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=total)
    rng = np.random.default_rng(0)
    t0 = time.time()
    print(f"{len(train)} training chunks, {len(val)} check chunks, device {dev}", flush=True)
    for p in range(a.passes):
        for f in rng.permutation(train):
            z = np.load(f)
            imgs, labels = z["imgs"], z["labels"]
            for _ in range(a.steps):
                x, lab = crops(imgs, labels, rng, a.batch)
                heat, off, msk = (torch.from_numpy(t).to(dev) for t in targets(lab, CROP, CROP))
                xb = torch.stack([to_tensor(im) for im in x]).to(dev)
                ph, po = net(xb)
                loss = focal(ph, heat) + (F.l1_loss(po * msk, off * msk, reduction="sum") / msk.sum().clamp(min=1))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            del imgs, labels, z
        torch.save(net.state_dict(), out)
        print(f"pass {p + 1}/{a.passes}  loss {loss.item():.3f}  {time.time() - t0:.0f} s", flush=True)
        evaluate(net, dev, val)


if __name__ == "__main__":
    main()
