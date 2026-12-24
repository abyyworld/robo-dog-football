# Robot dog football: the details

The short version is the [README](../README.md). Run every command here from the project's main folder.

Two robot dogs play 1v1 football in MuJoCo: a Unitree **Go2** (blue) against a Unitree **A2** (red).
They are the same two models as our real robots, so the code is laid out to move onto them later.

Videos:
- [videos/match_realistic.mp4](../videos/match_realistic.mp4): the current version on realistic physics (motors, battery, heat, air, bumpy turf, sensor noise and offsets, delays, rendered head cameras with a ball detector, self-localisation from lidar and odometry: the coloured rings show where each robot thinks it is), RL player on the Go2 vs hand-written player on the A2, 45 s
- [videos/match_selfplay.mp4](../videos/match_selfplay.mp4): RL player (self-play, fine-tuned in full physics) on the Go2 vs hand-written player on the A2, both on RL walking
- [videos/match_rl.mp4](../videos/match_rl.mp4): hand-written players on RL walking
- [videos/match_scripted.mp4](../videos/match_scripted.mp4): first version, everything hand-written

## Run it

Needs [uv](https://docs.astral.sh/uv/). Tested on macOS (Apple silicon), Python 3.12, MuJoCo 4.0.

```bash
uv sync --group rl                                                       # the ball detector needs PyTorch
uv run robo-dog-football --seconds 25 --seed 2 --out videos/match_rl.mp4 # record a match (RL walking)
uv run robo-dog-football --walker scripted --seconds 28 --seed 3 --out videos/match_scripted.mp4
uv run robo-dog-football --seconds 60 --seed 0 --out ""                  # headless, just print the score
uv run mjpython -m robo_dog_football.match --view                        # watch live (macOS needs mjpython)
uv run python scripts/eval_walk.py --walker rl                            # command tracking test
uv run python scripts/push_test.py --walker rl --push 1.6                 # shove test, counts falls
uv run robo-dog-football --home-player rl --seconds 28 --seed 4 --out videos/match_selfplay.mp4
uv run python scripts/eval_player.py --matches 8 --seconds 60             # RL player vs hand-written
uv run python scripts/eval_player_batch.py                                # same, 256 matches at once
uv run robo-dog-football --home-player rl --seconds 30 --seed 8 --temp 14 --wind 2 0 --out videos/match_realistic.mp4
uv run python scripts/check_realism.py                                    # physics models vs their target numbers
uv run python scripts/fit_power.py                                        # power draw vs the real robots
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
A simple referee stands a fallen robot back up and re-drops the ball at the centre when it
goes out of play or stays within 30 cm of one spot for 10 s (stuck against the boards).

Pitch: 8 m x 5.2 m with side boards, 1.6 m wide goals, a 22 cm ball.

## Realism

Everything runs on real-world physics by default (`src/robo_dog_football/realism.py`). Numbers
come from Unitree, FIFA and published papers where they exist; the ones marked EST in the code
are engineering estimates where nothing is published. `uv run python scripts/check_realism.py`
prints each model next to its target.

| Factor | How it is modelled | Main numbers and sources |
|---|---|---|
| Motor torque and speed | MuJoCo 4 DC motor actuator: torque capped by the current limit and by back-EMF against the battery voltage, so torque falls off near top speed | Go2 hip/thigh 23.7 N m, 30.1 rad/s; calf 45.43 N m, 15.7 rad/s (Unitree URDF; GO-M8010-6 motor: 30 rad/s at 24 V). A2 hip/thigh 120 N m, 22 rad/s; calf 180 N m, 14.7 rad/s (Unitree A2 URDF) |
| Motor losses | Copper loss R I^2 from a Go2 motor teardown (0.44 ohm line resistance, Kt 0.26 N m/A, 6.33:1 gear): R = 0.077 ohm at the joint. A2: EST, scaled from the Go2 motor | simplexitypd.com Go2 motor teardown |
| Joint friction and rotor inertia | Go2: damping 0.1, dry friction 0.2 N m, armature 0.01 / 0.02 (calf), from Unitree's own model and RL repo. MuJoCo Menagerie's Go2 has damping 2.0, 20x higher, which wasted a lot of power | unitree_mujoco, unitree_rl_mjlab |
| Motor heat | Temperature per motor (first-order thermal model, air temperature as the sink), heated by copper loss, joint friction and damping (gearbox, bearings) and driver loss. The driver derates torque from 75 C and stops at 85 C | Go2-W runs stopped near 85 C after 26 to 36 min (arXiv 2606.21387); heat capacity EST from the 0.53 kg motor |
| Battery | Voltage falls with charge and in the cold, sags under load, and sets the motors' top speed. Charge drains with every joule used | Go2: 33.6 V full, 28 V empty, 236.8 Wh (unitree.com/go2). A2: 50.4 V, 907.2 Wh (unitree.com/a2) |
| Energy | Per joint R I^2 + tau w, braking power only partly recovered, plus the computer and sensors (idle draw EST) | Check against the real Go2: model 112 W standing and 143 W walking at 0.5 m/s, measured 119 W and 191 W (arXiv 2509.01765) |
| Air | Density from temperature and pressure (gas law), viscosity from temperature, optional wind. Drag on the ball and the robots | Ball drag coefficient 0.5 below the drag crisis (Hong and Asai 2014); at 5 m/s drag slows the ball about 0.65 m/s^2 |
| Ball | Size 5, 0.43 kg, hollow shell, spin lift (Magnus). Bounce follows inflation pressure, which follows the air temperature, and the cover loses bounce in the cold | IFAB Laws of the Game; FIFA ball test (2 m drop: 135 to 155 cm at 20 C, at least 125 cm at 5 C) |
| Pitch surface | `turf`, `grass` or `indoor`: foot grip, ball rolling slowdown and ball bounce | FIFA turf: ball roll 4 to 10 m from a 1 m ramp (about 0.8 m/s^2), rebound 0.6 to 1.0 m from 2 m. Foot grip EST (Go2 foot on tile measured 1.14) |
| Uneven, soft ground | Height field with smooth random bumps about 0.5 m across: 3 mm std on turf, 6 mm on grass, flat indoors (EST; 12 mm made grass lumpier than a playable pitch). Outdoor pitches fall from the centre line to the touchlines for drainage (0.5 % turf, 0.8 % grass, EST from the usual 1:200 to 1:100), so a slow ball drifts to the side. Grass has divots (6 to 10 cm across, 1 to 3 cm deep, EST). The A2's stiff feet get the surface's give (4 to 6 mm, EST); the Go2 model's feet are already soft (13 mm) | FIFA turf vertical deformation about 4 to 11 mm under the Artificial Athlete |
| Mud | `--surface mud`: a worn, wet grass pitch: foot grip 0.45, the ball slows at 2 m/s^2 and barely bounces, feet sink 15 mm, many divots (all EST) | |
| Rain | `--wet`: foot grip x0.8, the ball skids further (rolling slowdown x0.75), bounces less and soaks up 5 % water (EST) | rubber on concrete 0.6 to 0.85 dry, 0.45 to 0.75 wet |
| Ball pressure | `--ball-pressure` 0.6 to 1.1 bar (the legal range): softer ball, less bounce | IFAB Laws of the Game |
| Sensors | IMU and joint encoder noise, as used for Go2 sim-to-real (legged_gym, Isaac Lab, mjlab), plus a fixed per-robot encoder calibration offset and gyro bias | joint angle 0.01 rad, joint speed 1.5 rad/s, gyro 0.2 rad/s, gravity 0.05; encoder offset up to 0.015 rad (mjlab); gyro bias 0.02 rad/s (EST) |
| Vision | Each robot has a front camera on its head (120 degree view, tilted 10 degrees down). In matches it renders real images 15 times a second; a detector finds the ball in them (MuJoCo's segmentation image stands in for a trained detector such as YOLO, missing balls under about 12 px wide), and the ball's position comes from casting a ray from the camera onto the ground, with a 0.5 degree camera tilt error from the IMU (EST). The ball's position is measured relative to the robot, so it lands in the frame the robot believes it is in. When the ball is out of sight each robot keeps a guess (last sighting, rolling on and slowing down) and knows how long ago it saw it; the hand-written player turns on the spot to look for it after 1 s, the RL player after 2 s. Training uses a fast model fitted to the camera detector (`scripts/calibrate_vision.py`): per-axis error 0.5 cm + 1.9 cm x distance^2, 97 % detection in view, and a blind zone in front of the feet (0.45 m Go2, 0.7 m A2) where the ball is under the camera | Go2 front camera 120 degrees, 1280x720, and L1 lidar 360 x 90 degrees, 0.05 to 30 m ([unitree.com/go2](https://www.unitree.com/go2/), [RoboStore](https://robostore.com/blogs/news/go2-edu-robot-advanced-sensors-4d-lidar-and-ai-computing-power-for-true-autonomy)); the A2 has front and rear lidars |
| Falls | A robot tilted over 60 degrees has fallen; it stays out of play for 3 s while it gets up (Unitree recovery stand, EST) | |
| Gearbox backlash | The encoders sit on the motors, before the gearbox, so the joint angle they report is off by half the backlash in the direction of the load (0.2 degree backlash, EST) | |
| Self-localisation and the other robot | Nobody is told where they are (see "Finding itself" below): leg odometry, a lidar and the coloured goal nets, combined in a particle filter that also handles being picked up and moved. The other robot is found in the lidar points that do not fit the pitch map | Go2 L1 lidar 360 x 90 degrees, +-2 cm; A2 front and rear lidars |
| Delays | 4 to 32 ms from policy to motors; the players see the ball through a camera 0.1 s late | walk-these-ways and DribbleBot use 30 ms action lag; DribbleBot camera 20 to 60 ms; quadruped goalkeeper 80 to 100 ms and 5 cm ball noise |
| Mass | A2 base +1.93 kg so the robot weighs the official 42 kg with batteries | unitree.com/a2 |

Set the conditions for a match:

```bash
uv run robo-dog-football --home-player rl --temp 5 --surface grass --wind 3 0 --battery 0.3 0.9
uv run robo-dog-football --pressure 850 --out ""      # high altitude (about 1500 m): thinner air
uv run robo-dog-football --surface grass --wet --ball-pressure 0.6 --out ""   # rain, soft ball
uv run robo-dog-football --surface mud --out ""                                # worn muddy pitch
uv run robo-dog-football --vision model --out ""      # fast vision model instead of rendered cameras
uv run python scripts/calibrate_vision.py             # camera detector accuracy, fit for the fast model
uv run robo-dog-football --ideal --out ""             # no noise, delays or camera limits
uv run python scripts/long_match.py --minutes 10 --temp 30                    # battery and heat over a long game
```

Training randomises all of this: every walking environment gets its own weather, surface and
bumps, rain, battery charge, motor strength and constant, PD gains, joint friction, payload
and centre of mass, warm or cold motors, sensor offsets and a control delay; every training
match gets its own weather, surface, rain, wind, ball pressure and batteries.

What the camera showed: a single camera judges distance badly at range. With the Go2's
camera about 0.25 m above the ball's centre, a 0.5 degree tilt error moves a ball 4 m away by
50 to 70 cm, so far balls are
placed far less accurately than near ones (median error 4 cm under 2 m, 18 cm at 3 to 4 m,
about 60 cm at 4 to 6 m). And a ball being dribbled is mostly under the camera, so the
players must track it from memory.

What cannot be done in simulation: Unitree publishes no A2 motor, battery-resistance or
heat data, so those numbers are estimates until they are measured on our robots. The tools
for that are ready (see "Measuring our robots" below).

## Finding itself (self-localisation and the kidnapped robot problem)

The robots are not told where they are. Each one works it out (`localization.py`):

- **Leg odometry**: how far the walking controller thinks the body moved, with a per-robot
  scale error of up to 5 %, noise from foot slip, and a gyro yaw drift (EST).
- **Lidar**: real ray casts in MuJoCo from the Go2's L1 on its head and the A2's front and
  rear lidars, 360 returns per scan at 10 Hz with 2 cm noise. Each robot uses the slice of its
  3D scan 25 cm above the ground (levelled with the IMU), which cuts the boards, goal nets and
  the other robot; its own body is masked out. The Go2's body hides about a third of its view.
- **Particle filter** (Monte Carlo localisation): thousands of guesses of (x, y, heading),
  moved by odometry and scored against a map of the boards and goals. While lost it uses
  5000 guesses and a loose match, then 400 and a tight match once it has locked on.
- **Goal colours**: the pitch looks the same turned round, so the lidar cannot tell the ends
  apart. The camera can: the blue and red goal nets give a bearing to a known goal. A few
  guesses are always kept on the mirror image, so a robot with the ends swapped corrects itself.
- **Kidnapped robot**: if the scans suddenly fit much worse than they have been (it was
  carried, knocked over or slid), the filter scores 20 000 random poses against the current
  scan and adds the best 1500 as new guesses, and keeps adding random ones until the fit is
  back (augmented MCL with sensor resetting). At kickoff the referee's game controller tells
  each robot it has been placed in its own half, as in RoboCup, and nothing more.
- **The other robot**: lidar points more than 18 cm from any wall or net are clustered; the
  biggest cluster is the other robot. Its heading comes from the cluster's long axis and its
  motion (poor: a slice of a robot looks much the same from both ends).

Test (`scripts/kidnap_test.py`): every 15 s one robot is picked up and put down somewhere
random, facing any way, without being told.

| | Result |
|---|---|
| Random kidnaps (40) | all recovered, median 0.2 s, 90 % within 0.8 s |
| Kidnapped onto the mirror image (40), where the lidar sees exactly the same | 39 recovered, median 0.2 s; 1 stayed on the wrong end |
| Same with rendered cameras finding the goal nets in real images (20) | all recovered, median 0.2 s, 90 % within 0.4 s |
| Normal play, own position | median 2 cm, 90 % within 3 to 6 cm; heading 0.1 degree |
| Normal play, where it sees the other robot | Go2 sees the A2 to 26 cm (it sees the A2's legs), A2 sees the Go2 to 9 cm |

With self-localisation on, the player from the previous round still beats the hand-written
player 21 - 11 (66 %) over 60 full one-minute matches, so it keeps working when nobody tells
it where it is. Retraining it for 100 iterations on the fast localisation model below did
not help (13 - 10 and 12 - 11 for the last two checkpoints), so the player was kept.

Training uses a fast model of all this, fitted by `scripts/calibrate_localization.py`: 3 cm
own-position noise, the measured rate and length of lost spells, a short settling time after
each kickoff, and the measured errors on the other robot.

```bash
uv run python scripts/kidnap_test.py --matches 10 --seconds 90
uv run python scripts/kidnap_test.py --matches 10 --seconds 90 --mirror
uv run python scripts/calibrate_localization.py
```

## Measuring our robots

`tools/real_robot/log_lowstate.py` records a real Go2 or A2 while you walk it with its
remote: battery voltage and current, and every motor's angle, speed, torque and
temperature. It only listens to the robot's state stream and sends no commands.
`tools/real_robot/fit_from_log.py` then fits the sim to the log: idle power, motor winding
resistance, how much braking power goes back to the battery, motor heating (resistance to
air and heat capacity), and battery internal resistance, printed next to the values the sim
uses now.

```bash
pip install unitree_sdk2py                       # on a computer wired to the robot
python tools/real_robot/log_lowstate.py --iface eth0 --out a2_walk.csv --air-temp 21
uv run python tools/real_robot/fit_from_log.py a2_walk.csv --robot a2
```

Walk the robot for 15 to 30 minutes from cold motors, so they warm up enough to fit. The
fitting was checked on a 15-minute log made by the sim itself: it recovered the winding
resistance within 8 %, idle power and battery resistance exactly, and the motor heating time
constant (about 18 min) with each part within about 25 %. The logger has not been run on
hardware yet; it follows the Go2's message format in Unitree's SDK, and the A2 may need a
different import.

A 10-minute match at 30 C (`scripts/long_match.py`): the Go2 used 35 Wh (15 % of its
236.8 Wh battery, about 210 W average, so about 68 min of play per charge, inside Unitree's
1 to 2 h) and the A2 55 Wh (6 % of 907 Wh, about 330 W). The hottest motors warmed from
30 C to about 45 C, about 1.4 C per minute, so torque derating would start after roughly
half an hour of continuous play; the real Go2-W stopped at 85 C after 26 to 36 min.

Related work we compared against: DribbleBot (MIT, Go1 dribbling, size 3 ball, randomised
ball drag and camera delay), the quadruped goalkeeper (Mini Cheetah), DexDribbler (Go1),
quadruped team soccer (Go1, CoRL 2025) and DeepMind's OP3 humanoid soccer. No published Go2
or A2 football work was found.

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

**Retrained on realistic physics** (see Realism above). The walkers above were trained on
ideal motors with MuJoCo Menagerie's high Go2 joint damping. They were retrained from there:
400 iterations with all the randomisation, sensor noise and delays, then 250 more with
shoves up to 1.3 m/s (about 45 min in all, both robots at once). The old walkers are kept as
`policies/<robot>_walk_ideal.npz`.

| On realistic physics | Old walkers (`_ideal`) | New walkers |
|---|---|---|
| Falls per robot-minute, 512 randomised robots (Go2 / A2) | 0.38 / 0.54 | 0.08 / 0.02 |
| Speed tracking error (mean squared, m^2/s^2, Go2 / A2) | 0.134 / 0.232 | 0.038 / 0.036 |
| Falls in 4 x 40 s with 1.6 m/s shoves (Go2 / A2) | 5 / 10 | 2 / 2 |
| Average power in the shove test (Go2 / A2) | 302 W / 558 W | about 180 W / 270 W |
| Tracks 1.2 m/s forward (Go2 / A2) | | 1.14 / 1.21 |

The new walkers also use about half the power, because they no longer fight the old, too
high joint damping and they learned under a power penalty.

**Second round: bumpy ground and sensor offsets.** Both walkers were trained further on the
bumpy, giving ground with fixed encoder and gyro offsets and delays up to 32 ms (A2: 550
iterations, Go2: 700; the Go2's later rounds got noisier, so an earlier one is kept). In the
hardest test (512 robots, every condition randomised including rain, low batteries, weak
motors and 1.3 m/s shoves every 4 to 8 s): the A2 falls 0.012 times per robot-minute with
tracking error 0.053; the Go2 0.16 times and 0.091. The small Go2 finds lumpy grass the
hardest. On the match pitch with 1 m/s shoves both stayed up in 5 of 6 runs.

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

**Retrained on realistic physics.** Moved onto realistic physics with the old walkers, that
player's goal share fell from 71% to 47%; with the new walkers it was back to 64%. Both
training stages were then rerun with realism: 150 more iterations of 2D self-play with the real
ball slowdown and air drag and the camera delay and noise (`player_2d_real.npz`), then 150
iterations of full-physics fine-tuning in matches with random weather, surfaces, wind and
battery levels (iteration 125 kept). The previous player is kept as `player_ideal.npz`.

| Realistic physics, vs the hand-written player (2 seeds, about 4 h of play per robot) | Goals for - against | Goal share |
|---|---|---|
| Previous player (`player_ideal.npz`) | 181 - 104 | 64% |
| Retrained player (`player.npz`) | 237 - 114 | 68% |

Head to head the retrained player beats the previous one 108 - 74. It now plays about as well
as the A2 as it does as the Go2. Goals are rarer than before: the ball slows down faster on
turf, and the players see it 0.1 s late and with noise, like a real camera.

**Second round: limited vision.** The player now gets two more inputs (ball in sight now,
time since last seen) and has to keep track of a ball it cannot always see: 120 degree
camera, hidden behind the other robot, worse at range. Its network was widened with zero
weights for the new inputs (`scripts/expand_player_obs.py`), then trained 250 iterations of
2D self-play and 150 of full-physics fine-tuning (iteration 100 kept). The hand-written
player plays under the same vision limits and turns to look when it loses the ball. The
robots see the ball about 80 % of the time.

| With limited vision, bumpy ground, final walkers (vs the hand-written player) | Goals for - against | Goal share |
|---|---|---|
| Previous player (`player_real.npz`, no vision inputs) | 92 - 66 | 58% |
| Vision-trained player (`player.npz`) | 110 - 52 | 68% |

Head to head (before the last walker update) the vision-trained player beat the previous one
124 - 70.

**Third round: tested in the full match loop.** The batched training matches said the
vision-trained player won about 64 % of goals, but in the full match (1 ms physics, rendered
cameras) it lost: 15 - 29 and 12 - 31 over 60 one-minute matches, nearly all as the A2. Logging
the play before each goal found the cause. The referee re-dropped the ball at the centre
whenever it rolled slower than about 1 m/s for 6 s, which happened all the time; the robots
did not see the re-drop, and the RL player, which had never learned to search, stood at the
sideline facing away from the ball for 10 s or more. The hand-written player turns to look
after 1 s. Ruled out on the way: camera vs fast vision model, decision rate (10 vs 50 Hz),
1 ms vs 4 ms physics, falls.

Fixes, now the same in training and in the match: the referee only re-drops a ball that stays
within 30 cm for 10 s; the RL player turns on the spot when it has not seen the ball for 2 s;
the hand-written player in training is the same as in the match (10 % faster than before,
keeps clear of the other robot, right of way for the robot on the ball); a robot counts as
fallen past 60 degrees of tilt in both. Then 100 iterations of full-physics fine-tuning
(iteration 50 kept).

| Full match loop vs the hand-written player (one-minute matches, half on each robot) | Goals for - against |
|---|---|
| Previous player, before the fixes (60 matches, rendered cameras) | 15 - 29 |
| Previous player, after the fixes (40 matches) | 9 - 10 |
| New player (`player.npz`, 100 matches, fast vision model) | 25 - 17 (60 %) |
| New player (`player.npz`, 60 matches, rendered cameras) | 24 - 5 (83 %): 20 - 3 as the A2, 4 - 2 as the Go2 |
| Hand-written against itself (40 matches) | 13 goals in all |

Goals are rare in the full match (about one every two to three minutes), so these samples are
small. The previous player is kept as `player_vis.npz`.

```bash
uv run python scripts/eval_camera_matches.py --matches 60 --workers 10          # full match loop, rendered cameras
# each match is saved as it ends (policies/eval_runs/); rerun the same command to resume
uv run python scripts/eval_camera_matches.py --vision model --matches 100       # same with the fast vision model
uv run python scripts/eval_camera_matches.py --policy scripted --matches 40     # hand-written vs hand-written
uv run --group rl python scripts/finetune_player.py --init player_ft_cam --tag _final --iters 100
```

```bash
uv run --group rl python scripts/train_walk.py --robot go2 --iters 400 --resume policies/go2_walk_ideal.pt --tag _real
uv run --group rl python scripts/train_player.py --iters 150 --resume policies/player_2d.pt --tag _real
uv run --group rl python scripts/finetune_player.py --iters 150 --init player_2d_real --tag _real
uv run --group rl python scripts/expand_player_obs.py policies/player_2d_real.pt policies/player_2d_vis.pt
uv run --group rl python scripts/train_player.py --iters 250 --resume policies/player_2d_vis.pt --tag _vis
uv run --group rl python scripts/finetune_player.py --iters 150 --init player_2d_vis --tag _vis
uv run python scripts/walk_batch_check.py --robot go2                    # walking under every condition
```

## Files

```
src/robo_dog_football/
  realism.py     motors, battery, heat, air, pitch surfaces, ball, sensor noise and delays
  vision.py      head cameras and the camera-based ball detector
  localization.py lidar, leg odometry, particle filter (self-localisation), opponent from lidar
  scene.py       pitch, goals, ball, cameras; attaches both robots
  gait.py        hand-written trot walking controller (velocity command -> torques)
  rl_walker.py   learned walking controller (same interface)
  rl_player.py   learned football player (self-play)
  rl/            walking env, reference trot, 2D football sim, batched full match, PPO
  player.py      hand-written football behaviour (game state -> velocity command)
  match.py       game loop, scoring, video recording, CLI
policies/        trained walking policies (numpy weights) and training logs
scripts/         training, evaluation and test scripts
tools/real_robot logging a real robot and fitting the sim to it
assets/go2  Unitree Go2 from MuJoCo Menagerie (BSD-3-Clause)
assets/a2   Unitree A2 from unitreerobotics/unitree_mujoco (BSD-3-Clause)
```

## Next steps

- Measure our own robots to replace the estimates: motor temperatures and battery current
  from `LowState` during a walk, and the A2's motor data, which Unitree does not publish.
- Make our walking as efficient as Unitree's: the sim A2 uses about 280 W at 1.1 m/s where the
  real one averages under 180 W.
- Try the walking policies on the real robots.
- Train the full-physics stage with more self-play against itself, not only fixed opponents.
- The RL Go2 falls more in the full match than in training (about 1 a minute); train the
  walkers in contact with the other robot and the ball.
- Real kicks with a front leg, instead of pushing the ball.
- Bridge to the real robots: ball and robot tracking plus `SportClient.Move`.
