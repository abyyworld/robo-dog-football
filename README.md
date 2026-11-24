# robo-dog-football

Two robot dogs play 1v1 football in MuJoCo: a Unitree **Go2** (blue) against a Unitree **A2** (red).
They are the same two models as our real robots, so the code is laid out to move onto them later.

![match video](videos/match.mp4)

## Run it

Needs [uv](https://docs.astral.sh/uv/). Tested on macOS (Apple silicon), Python 3.12, MuJoCo 4.0.

```bash
uv sync
uv run robo-dog-football --seconds 28 --seed 3 --out videos/match.mp4   # record a match
uv run robo-dog-football --seconds 60 --seed 0 --out ""                  # headless, just print the score
uv run mjpython -m robo_dog_football.match --view                        # watch live (macOS needs mjpython)
uv run python scripts/test_gait.py                                        # check both robots walk
```

Options: `--home` and `--away` pick `go2` or `a2` for each side, `--seed` changes kickoff positions.

## How it works

Two layers, the same split as on the real robots:

1. **Player** (`player.py`): reads robot, ball and opponent positions and outputs a velocity command
   `(vx, vy, wz)`. It gets behind the ball on the line to the goal, then dribbles it in. It walks
   around the ball instead of through it, and keeps a safe gap from the other robot (the robot
   on the ball has right of way).
2. **Walking** (`gait.py`): turns `(vx, vy, wz)` into motor torques with a trot gait: foot paths,
   leg inverse kinematics, joint PD with velocity feed-forward, gravity feed-forward and a
   Raibert-style foot placement correction. It tracks commands to within a few percent
   (Go2 up to about 1.2 m/s, A2 about 1.6 m/s).

On the real Go2 and A2, Unitree's built-in walking controller already takes `(vx, vy, wz)`
(`SportClient.Move` in `unitree_sdk2`), so the player layer can drive them directly once ball and
robot positions come from a camera or motion capture.

`match.py` runs the game: kickoff, goal detection, score, a 2 s celebration, then a new kickoff.
A simple referee stands a fallen robot back up and re-drops a ball that is stuck or out of play.

Pitch: 8 m x 5.2 m with side boards, 1.6 m wide goals, a 22 cm ball.

## Files

```
src/robo_dog_football/
  scene.py    pitch, goals, ball, cameras; attaches both robots
  gait.py     trot walking controller (velocity command -> torques)
  player.py   football behaviour (game state -> velocity command)
  match.py    game loop, scoring, video recording, CLI
scripts/test_gait.py
assets/go2  Unitree Go2 from MuJoCo Menagerie (BSD-3-Clause)
assets/a2   Unitree A2 from unitreerobotics/unitree_mujoco (BSD-3-Clause)
```

## Next steps

- Train the walking layer with RL (MuJoCo Playground / MJX) so it is robust to pushes and
  matches the real robots better, then sim-to-real on the Go2 and A2.
- Train the player layer with self-play RL on top of the walking layer.
- Real kicks with a front leg, instead of pushing the ball.
- Bridge to the real robots: ball and robot tracking plus `SportClient.Move`.
