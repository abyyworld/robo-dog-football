"""A learned ball detector on rendered camera images, as a real robot would run.

- `degrade`: makes clean MuJoCo renders look like a real camera: exposure and white-balance
  changes, gamma, motion blur from the head turning, sensor noise and JPEG compression (EST
  ranges, typical for small robot cameras).
- `set_lighting`: sun strength and direction change from match to match (cloud, time of day).
- `BallNet`: a small fully convolutional network (CenterNet style): a heatmap of where ball
  centres are, at 1/4 resolution, plus a sub-cell offset. It sees only the image, so it can be
  fooled by white lines, goal posts and the robots' white legs, and miss small or blurred balls.
- `Detector`: runs the network on one frame and returns the ball's pixel centre, or None.
Trained by scripts/train_ball_detector.py on frames from scripts/make_ball_dataset.py.
"""

import io
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parent.parent.parent / "policies" / "ball_detector.pt"
PRETRAINED_WEIGHTS = WEIGHTS.with_name("ball_detector_mnv3.pt")
STRIDE = 4
THRESHOLD = 0.65


def set_lighting(model, rng):
    """Random sun strength and direction for this match."""
    for i in range(model.nlight):
        model.light_diffuse[i] = np.clip(model.light_diffuse[i] * rng.uniform(0.5, 1.15), 0, 1)
        d = model.light_dir[i] + rng.normal(0, 0.25, 3)
        d[2] = -abs(d[2]) - 0.3
        model.light_dir[i] = d / np.linalg.norm(d)
    model.vis.headlight.diffuse[:] = np.clip(model.vis.headlight.diffuse * rng.uniform(0.6, 1.3), 0, 1)
    model.vis.headlight.ambient[:] = np.clip(model.vis.headlight.ambient * rng.uniform(0.6, 1.3), 0, 1)


def degrade(rgb, rng, blur_px=0.0):
    """Clean render (H, W, 3) uint8 -> what a real camera would deliver. blur_px: motion blur
    length in pixels (head turning during the exposure)."""
    from PIL import Image
    x = rgb.astype(np.float32) / 255.0
    x = x * rng.uniform(0.6, 1.4) * rng.uniform(0.9, 1.1, 3)          # exposure, white balance
    x = np.clip(x, 0, 1) ** rng.uniform(0.8, 1.25)                      # gamma
    n = int(round(abs(blur_px)))
    if n >= 2:                                                           # horizontal motion blur
        c = np.cumsum(np.pad(x, ((0, 0), (n, 0), (0, 0))), axis=1)
        x = (c[:, n:] - c[:, :-n]) / n
    x = x + rng.normal(0, rng.uniform(0.005, 0.03), x.shape)            # sensor noise
    img = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(rng.uniform(50, 90)))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def _net(arch="scratch", pretrained=False):
    """arch "scratch": BallNet trained from nothing. arch "mnv3": the first layers of
    MobileNetV3-small (ImageNet weights when pretrained=True) at 1/4, 1/8 and 1/16 resolution,
    merged back to 1/4 with the same heatmap and offset heads, then fine-tuned on our frames."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    if arch == "mnv3":
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        feats = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None).features

        class BallNetMNV3(nn.Module):
            def __init__(self):
                super().__init__()
                self.s4, self.s8, self.s16 = feats[:2], feats[2:4], feats[4:7]    # 16, 24, 40 channels
                self.merge = nn.Sequential(nn.Conv2d(16 + 24 + 40, 48, 3, padding=1), nn.BatchNorm2d(48),
                                           nn.ReLU(inplace=True), nn.Conv2d(48, 48, 3, padding=1),
                                           nn.BatchNorm2d(48), nn.ReLU(inplace=True))
                self.heat = nn.Conv2d(48, 1, 1)
                self.off = nn.Conv2d(48, 2, 1)
                self.heat.bias.data.fill_(-4.0)
                self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
                self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

            def forward(self, x):
                x = ((x * 0.25 + 0.45) - self.mean) / self.std      # to_tensor's scaling -> ImageNet's
                a = self.s4(x)
                b = self.s8(a)
                c = self.s16(b)
                size = a.shape[-2:]
                f = self.merge(torch.cat([a, F.interpolate(b, size, mode="bilinear"),
                                          F.interpolate(c, size, mode="bilinear")], 1))
                return self.heat(f), self.off(f)
        return BallNetMNV3()

    def block(i, o, s=1, d=1):
        return [nn.Conv2d(i, o, 3, s, padding=d, dilation=d), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    class BallNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(*block(3, 16, 2), *block(16, 32, 2), *block(32, 32),
                                      *block(32, 48, 1, 2), *block(48, 48, 1, 4), *block(48, 48, 1, 8),
                                      *block(48, 48))
            self.heat = nn.Conv2d(48, 1, 1)
            self.off = nn.Conv2d(48, 2, 1)
            self.heat.bias.data.fill_(-4.0)

        def forward(self, x):
            f = self.body(x)
            return self.heat(f), self.off(f)
    return BallNet()


def to_tensor(rgb):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(rgb)).float().permute(2, 0, 1) / 255.0
    return (x - 0.45) / 0.25


class Detector:
    def __init__(self, path=None, threshold=THRESHOLD):
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        if path is None:
            path = PRETRAINED_WEIGHTS if PRETRAINED_WEIGHTS.exists() else WEIGHTS
        state = torch.load(path, map_location="cpu")
        arch = "mnv3" if any(k.startswith("s4.") for k in state) else "scratch"
        self.net = _net(arch)
        self.net.load_state_dict(state)
        self.net.eval()
        self.threshold = threshold

    def __call__(self, rgb):
        """Returns (u, v, confidence) of the most likely ball in pixels, or None."""
        with self.torch.no_grad():
            h, o = self.net(to_tensor(rgb)[None])
        h = self.torch.sigmoid(h[0, 0]).numpy()
        i = int(h.argmax())
        r, c = divmod(i, h.shape[1])
        if h[r, c] < self.threshold:
            return None
        o = o[0, :, r, c].numpy()
        return ((c + 0.5 + o[0]) * STRIDE, (r + 0.5 + o[1]) * STRIDE, float(h[r, c]))
