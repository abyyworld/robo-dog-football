"""Camera frames for training the ball detector: matches under random weather, pitches and
lighting; every 0.2 s each robot's head camera is rendered, degraded like a real camera
(ball_detector.degrade) and labelled with the ball's visible centre from the segmentation
image. Saved in chunks (data/ball/chunk_<seed>.npz), so it can be stopped and resumed.

    uv run python scripts/make_ball_dataset.py --matches 24 --seconds 60
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "ball"


def one(a):
    seed, seconds = a
    import mujoco
    from robo_dog_football import realism
    from robo_dog_football.ball_detector import degrade, set_lighting
    from robo_dog_football.match import Match
    from robo_dog_football.vision import HEIGHT, WIDTH
    rng = np.random.default_rng(seed)
    cond = realism.random_conditions(rng)
    m = Match("go2", "a2", seed, "rl", ("scripted", "scripted"), cond=cond, vision="model")
    set_lighting(m.m, rng)
    rgb_r = mujoco.Renderer(m.m, HEIGHT, WIDTH)
    seg_r = mujoco.Renderer(m.m, HEIGHT, WIDTH)
    seg_r.enable_segmentation_rendering()
    ball_geoms = np.array([i for i in range(m.m.ngeom) if m.m.geom_bodyid[i] == m.m.body("ball").id])
    cams = [m.m.camera(f"{p}front_cam").id for p in ("home/", "away/")]
    imgs, labels = [], []
    while m.time < seconds:
        m.run(0.2)
        for r, cam in enumerate(cams):
            rgb_r.update_scene(m.d, camera=cam)
            seg_r.update_scene(m.d, camera=cam)
            seg = seg_r.render()
            mask = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[..., 0], ball_geoms)
            npx = int(mask.sum())
            if npx:
                vs, us = np.nonzero(mask)
                lab = (us.mean(), vs.mean(), npx)
            else:
                lab = (-1.0, -1.0, 0)
            # head turning during a 10 ms exposure smears the image sideways
            wz = m.robots[r].base_vel()[1]
            blur = wz * 0.01 * (WIDTH / 2) / np.tan(realism.VISION.cam_fov / 2)
            imgs.append(degrade(rgb_r.render(), rng, blur))
            labels.append(lab)
    np.savez_compressed(OUT / f"chunk_{seed}.npz", imgs=np.array(imgs), labels=np.array(labels, np.float32))
    return seed, len(imgs), int(sum(l[2] > 0 for l in labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [s for s in range(a.matches) if not (OUT / f"chunk_{s}.npz").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, (s, a.seconds)) for s in todo]):
            print("chunk %d: %d frames, %d with the ball" % f.result(), flush=True)


if __name__ == "__main__":
    main()
