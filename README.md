# robo-dog-football

Two robot dogs play 1v1 football in MuJoCo: a Unitree **Go2** (blue) against a Unitree **A2** (red).
They are the same two models as our real robots, so the code is laid out to move onto them later.

Videos:
- [videos/match_selfplay.mp4](videos/match_selfplay.mp4): RL player (self-play, fine-tuned in full physics) on the Go2 vs hand-written player on the A2, both on RL walking
- [videos/match_rl.mp4](videos/match_rl.mp4): hand-written players on RL walking
- [videos/match_scripted.mp4](videos/match_scripted.mp4): first version, everything hand-written

## Run it

Needs [uv](https://docs.astral.sh/uv/). Tested on macOS (Apple silicon), Python 3.12, MuJoCo 4.0.

```bash
uv sync
uv run robo-dog-football --seconds 25 --seed 2 --out videos/match_rl.mp4 # record a match (RL walking)
uv run robo-dog-football --walker scripted --seconds 28 --seed 3 --out videos/match_scripted.mp4
uv run robo-dog-football --seconds 60 --seed 0 --out ""                  # headless, just print the score
uv run mjpython -m robo_dog_football.match --view                        # watch live (macOS needs mjpython)
uv run python scripts/eval_walk.py --walker rl                            # command tracking test
uv run python scripts/push_test.py --walker rl --push 1.6                 # shove test, counts falls
uv run robo-dog-football --home-player rl --seconds 28 --seed 4 --out videos/match_selfplay.mp4
uv run python scripts/eval_player.py --matches 8 --seconds 60             # RL player vs hand-written
uv run python scripts/eval_player_batch.py                                # same, 256 matches at once
```

Options: `--home` and `--away` pick `go2` or `a2` for each side, `--seed` changes kickoff positions,
`--walker` picks `rl` (default, uses `policies/*_walk.npz`) or `scripted`,
`--home-player` / `--away-player` pick `rl` (uses `policies/player.npz`) or `scripted` (default).

## How it works

Two layers, the same split as on the real robots:

1. **Player**: reads robot, ball and opponent positions and outputs a velocity command
   `(vx, vy, wz)`. Two versions:
   - `rl_player.py`: trained with self-play RL (see below), runs at 10 Hz.
   - `player.py`: hand-written. It gets behind the ball on the line to the goal, then dribbles
     it in, walks around the ball instead of through it, and keeps a safe gap from the other
     robot (the robot on the ball has right of way).
2. **Walking**: turns `(vx, vy, wz)` into joint torques. Two versions with the same interface:
   - `rl_walker.py` (default): a policy trained with PPO (residual RL, see below). It runs at
     50 Hz, outputs joint position targets, and a PD loop tracks them, which is how
     Unitree's low-level motor mode works on the real robots.
   - `gait.py`: hand-written trot with leg inverse kinematics, joint PD, velocity and gravity
     feed-forward and Raibert-style foot placement.

On the real Go2 and A2, Unitree's built-in walking controller already takes `(vx, vy, wz)`
(`SportClient.Move` in `unitree_sdk2`), so the player layer can drive them directly once ball and
robot positions come from a camera or motion capture.

`match.py` runs the game: kickoff, goal detection, score, a 2 s celebration, then a new kickoff.
A simple referee stands a fallen robot back up and re-drops a ball that is stuck or out of play.

Pitch: 8 m x 5.2 m with side boards, 1.6 m wide goals, a 22 cm ball.

## RL walking

Training code is in `src/robo_dog_football/rl/` and runs on a laptop CPU (no GPU needed):

```bash
uv run --group rl python scripts/train_walk.py --robot go2 --iters 600
uv run --group rl python scripts/train_walk.py --robot a2 --iters 600
```

- **Environment** (`walk_env.py`): 1024 copies of one robot on flat ground, stepped in parallel
  C threads with `mujoco.rollout`. Random velocity commands, random shoves, and randomised
  friction, payload and motor strength so the policy does not overfit one exact robot.
- **Observations** are what the real robot can measure: IMU (angular velocity, gravity
  direction), joint angles and speeds, the command, the last action and a gait clock.
- **Residual RL**: the policy adds corrections on top of a simple reference trot
  (`reference.py`). Learning from scratch got stuck standing still on CPU-sized budgets;
  starting from a rhythm that already steps made it learn in about 100 iterations.
- **PPO** (`ppo.py`): small actor-critic MLPs, GAE, adaptive learning rate. Weights are
  exported to `policies/<robot>_walk.npz` so the match runs the policy with numpy only.
- `scripts/modal_train.py` runs the same training on a Modal CPU machine if wanted.

Results after 600 iterations (about 35 min per robot on an M4, both trained at once):

| | Hand-written gait | RL policy |
|---|---|---|
| Tracks 0.8 / 1.2 m/s forward (Go2) | 0.80 / 1.19 | 0.80 / 1.20 |
| Tracks 0.8 / 1.2 m/s forward (A2) | 0.75 / 1.17 | 0.81 / 1.21 |
| Falls in 40 s with 1.0 m/s shoves (Go2, A2) | 2, 1 | 0, 0 |
| Falls in 40 s with 1.6 m/s shoves (Go2, A2) | 10, 5 | 2, 2 |
| Falls per 30 s match (8 seeds) | 1 to 5 | 0 to 2 |

## Self-play player

Training a football player inside the full physics sim would be far too slow on a laptop,
so the player is trained in a fast 2D version of the same pitch (`rl/soccer2d.py`, about
250k steps per second in numpy), then run on top of the RL walkers in MuJoCo.

- **2D sim**: each robot follows `(vx, vy, wz)` with the lag and speed limits measured from the
  RL walkers in MuJoCo. The ball is hit by a few contact discs per robot: the Go2's head and
  feet, but only the A2's feet, because in MuJoCo the ball rolls under the A2's body. Hit
  strength, ball friction and robot lag are randomised.
- **One policy for both robots and both ends**: observations are egocentric and mirrored so the
  policy always attacks +x, with flags for which robot it is and which it faces.
- **Warm start**: behaviour cloning from the hand-written player (5M examples, about 2 min).
  Self-play from scratch was learning too slowly on CPU.
- **Self-play PPO** (`scripts/train_player.py`): 4096 matches at once against a mix of the
  hand-written player (30%), frozen past versions of itself (40%) and its current self (30%).
  Rewards: +10 / -10 per goal, small terms for moving the ball towards the goal and getting
  to the ball, a penalty for bumping the other robot.

- **Fine-tuning in full physics** (`rl/match_env.py`, `scripts/finetune_player.py`): 256
  complete MuJoCo matches stepped together in C threads with `mujoco.rollout`, both robots on
  their RL walkers, about 230 times faster than real time. PPO continues from the 2D policy
  against the hand-written player and a frozen copy of the 2D policy, with an extra penalty
  for falling. Iteration 125 was kept: later iterations got more cautious and worse.

```bash
uv run --group rl python scripts/train_player.py --bc --iters 400   # 2D self-play, ~30 min on an M4
uv run --group rl python scripts/finetune_player.py --iters 125     # full physics, ~15 min
```

Results against the hand-written player (`eval_player_batch.py`: 256 full-physics matches at
once, about 2 hours of play per robot, policy on the Go2 in half and on the A2 in the other half):

| Player | Goals for - against | Goal share | Falls per min (Go2 / A2) |
|---|---|---|---|
| Behaviour cloning only (`player_bc.npz`) | 158 - 205 | 44% | 1.85 / 0.84 |
| 2D self-play (`player_2d.npz`) | 324 - 178 | 65% | 1.08 / 1.14 |
| 2D self-play + full-physics fine-tune (`player.npz`) | 302 - 123 | 71% | 0.89 / 0.83 |

On a second seed the fine-tuned player scored 69% against 62% for the 2D one, and beat the 2D
player head to head 321 - 289. In 8 one-minute matches in the normal (slower, 1 kHz) match
loop it beat the hand-written player 14 - 7. It is still weaker as the A2 than as the Go2.

## Files

```
src/robo_dog_football/
  scene.py       pitch, goals, ball, cameras; attaches both robots
  gait.py        hand-written trot walking controller (velocity command -> torques)
  rl_walker.py   learned walking controller (same interface)
  rl_player.py   learned football player (self-play)
  rl/            walking env, reference trot, 2D football sim, batched full match, PPO
  player.py      hand-written football behaviour (game state -> velocity command)
  match.py       game loop, scoring, video recording, CLI
policies/        trained walking policies (numpy weights) and training logs
scripts/         training, evaluation and test scripts
assets/go2  Unitree Go2 from MuJoCo Menagerie (BSD-3-Clause)
assets/a2   Unitree A2 from unitreerobotics/unitree_mujoco (BSD-3-Clause)
```

## Next steps

- Match the sim to the real Go2 and A2 (motor gains, latency, IMU noise), then try the
  walking policies on the real robots.
- Make the player stronger as the A2 (its ball contact is only through its legs).
- Train the full-physics stage with more self-play against itself, not only fixed opponents.
- Real kicks with a front leg, instead of pushing the ball.
- Bridge to the real robots: ball and robot tracking plus `SportClient.Move`.
