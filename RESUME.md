# RESUME: robo-dog-football

Read this first when picking the project up again. `docs/details.md` has the full results and run commands.

## What it is

Akbar's side research project: 1v1 robot dog football in MuJoCo, Unitree Go2 (blue) vs Unitree A2 (red), the same models as the real robots, built so the code can move onto them later. Private repo github.com/abyyworld/robo-dog-football.

No target venue or deadline has been recorded.

**Shelved (Dec 2026).** The owner judged it unpublishable and stopped work. The steps below are only for picking it up again.

## Status (last commit bfce5ba, 5 Dec 2026)

Done:
- Walking: learned walkers (residual RL on a scripted trot) for both robots, on realistic physics (motors, battery, heat, air, bumpy turf, backlash, sensor noise, delays). Code `src/robo_dog_football/rl_walker.py`, `rl/`. The runtime weights are the tracked `policies/*_walk*.npz` files.
- Player: an RL player (Go2) vs a hand-written player (A2). Runtime weights `policies/player*.npz`.
- Self-localisation: simulated lidar, leg odometry and a particle filter that also uses the goal colours (`localization.py`). Kidnap test (`scripts/kidnap_test.py`, model vision, 90 s, kidnap every 15 s, mirror poses): 40 of 40 kidnaps recovered (median 0.2 s); normal play position error median 2 cm.
- Rendered head cameras and a learned ball detector (`ball_detector.py`, `vision.py`):
  - `policies/ball_detector.pt`: trained from scratch. Finds 90% of visible balls, false detections in 11% of frames.
  - `policies/ball_detector_mnv3.pt`: ImageNet-pretrained MobileNetV3-small layers, fine-tuned. Finds 87%, false detections 3%. This is now the default (commit c650107).
- Earlier camera-match eval: 24-5 for the RL player (commit 0f776c2, `scripts/eval_camera_matches.py`, resumable).

Open problem (found 5 Dec, not fixed): the new match video `videos/match_realistic.mp4` (seed 8, 45 s, 0-0) looks bad. Akbar's words: the robots do "anything but scoring". A robot gets stuck standing over the ball, the localisation ring under each robot keeps jumping, and both robots miss a stationary ball, colliding with it or walking past it. The cause is not yet known.

## Next steps, in order

1. Diagnose the video problem. Run `scripts/diag_match.py cnn`, then `scripts/diag_match.py seg` (perfect detector). It prints per robot and per 5 s: localisation error, believed-ball error, time the ball was unseen, and distance to the ball. Wrap both in `~/.local/bin/heavy run`. About 10 to 20 minutes each. A first attempt was stopped before it finished.
   - If `seg` is also bad, the fault is in localisation or player control (approach, kick, perception-delay compensation), not the detector.
   - If only `cnn` is bad, check the detector on close-up balls. When a robot stands over the ball, the ball leaves the head camera's view.
2. Fix the cause, then remake the video:
   `uv run robo-dog-football --home-player rl --seconds 45 --seed 8 --temp 14 --wind 2 0 --vision camera --out videos/match_realistic.mp4`
   Compress it afterwards so it stays a few MB: `ffmpeg -i in.mp4 -vcodec libx264 -crf 28 -an out.mp4`.
3. Rerun the camera-match eval with the new detector and compare it with 24-5.
4. Optional: the detector has almost no test frames with a small, far ball (5 frames). Make more far-ball data with `scripts/make_ball_dataset.py` before claiming far-range results.

## Waiting on the owner

- None open. Two things Akbar said: Modal must not be used on any workspace until the hub says a spending limit is in place, and local runs must go through `heavy run`.

## Setup and regenerating ignored files

- `uv sync --all-groups` (Python 3.12 from `.python-version`). Use `--all-groups`, because syncing one group removes the packages of the others. Groups: `rl` (torch, torchvision), `cloud` (Modal).
- `data/ball/` (2.6 GB, 40 chunks of 300 frames, git-ignored): `uv run --group rl python scripts/make_ball_dataset.py`.
- Detector: `uv run --group rl python scripts/train_ball_detector.py --passes 6` (default `--arch mnv3`, about 75 min on the Mac; `--arch scratch` gives the old one). The ImageNet weights download from download.pytorch.org on the first run.
- `policies/*.pt` and `policies/*.out` are git-ignored. They are training checkpoints and logs; the matches run from the tracked `.npz` files and the two tracked detector `.pt` files. Training commands are in `docs/details.md` (`scripts/train_walk.py`, `train_player.py`, `finetune_player.py`).
- `policies/eval_runs/` (git-ignored) holds the saved per-match eval results; rerunning the eval scripts rebuilds it.

## Only on this Mac, not in git

- `data/ball/`: regenerable as above.
- `policies/*.pt` checkpoints and `policies/*.out` training logs. Not needed to continue.
- `policies/ball_detector_mnv3_rerun.pt` and `.out`: a stray second fine-tune run that scored worse (4.7% false detections). It can be deleted.
- The earlier chat transcript: `~/.claude/projects/-Users-abyyworld-Desktop-llms-working-here-robo-dog-football/8ffcd8a4-6a51-47d0-8835-5ae88a590a5a.jsonl` (23 MB). Grep it; never read it whole.
