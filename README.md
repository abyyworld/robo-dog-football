# Robot dog football

Two simulated robot dogs play football: the red one is coded, and the blue one learned to play.

[![The blue robot dog takes the ball past the red one and scores](videos/robot_dog_football.gif)](videos/robot_dog_football.mp4)

[Watch it with sound](videos/robot_dog_football.mp4). Blue is a Unitree Go2 and red is a Unitree A2.

## Run it

You need [uv](https://docs.astral.sh/uv/). Tested on a Mac with Apple silicon.

```bash
git clone https://github.com/abyyworld/robo-dog-football.git
cd robo-dog-football
uv run --group rl robo-dog-football --home-player rl --seconds 10 --out videos/match.mp4
```

This plays 10 seconds of the newest version and saves the video. The first run takes about two minutes, because it also sets everything up. For the match in the clip above, use the earlier version it came from:

```bash
git checkout b18d8f8
uv run robo-dog-football --home-player rl --seconds 28 --seed 4 --out videos/match.mp4
```

It takes about a minute and ends 2-0. Go back to the newest version with `git checkout main`.

## How it works

- **Walking:** both dogs learned to walk with reinforcement learning, on top of a simple coded trot.
- **Blue:** it first copied the coded player, then practised in a simple 2D version of the game, 4,096 matches at once, 70% of them against itself or older versions of itself. After that it trained in the full physics simulation.
- **Red:** it follows coded rules. Get behind the ball, line up with the goal, push the ball in.

## Results

Goals scored by the learned player and the coded one:

| Version | Test | Learned | Coded |
|---|---|---|---|
| Early, the one in the clip | 256 matches at once | 302 | 123 |
| Realistic physics and limited sight | 100 one-minute matches | 25 | 17 |
| The same, with simulated camera images | 60 one-minute matches | 24 | 5 |
| Dogs also work out where they are | 60 one-minute matches | 21 | 11 |

The learned player was the Go2 in half of the matches and the A2 in the other half. The newest version, which uses a trained ball detector, hasn't been measured yet.

## What is real and what isn't

- **All of it is simulation.** Nothing here has run on a real robot dog.
- **The clip shows the early version,** where both dogs are told exactly where everything is. It was filmed again from closer, and the sound was made afterwards from the match's own timing.
- **The latest version is much harder.** The dogs have to find the ball with a camera and work out where they are, on bumpy ground, with weaker motors as they heat up and the battery drains.

## What doesn't work yet

- Goals are rare with realistic physics, about one every two to three minutes.
- In [its newest video](videos/match_realistic.mp4), which ends 0-0, both dogs miss a ball that isn't moving and one gets stuck standing over it. I haven't found the cause.

## More

[docs/details.md](docs/details.md) has the physics, the training, every test and the training commands.

The code is under the [MIT licence](LICENSE). The robot models are by Unitree, under the BSD 3-Clause licence: [Go2](assets/go2/LICENSE) from MuJoCo Menagerie and [A2](assets/a2/LICENSE) from unitree_mujoco.
