"""Runs a 1v1 match (Go2 vs A2), keeps score, and optionally records a video.

    uv run robo-dog-football --seconds 25 --out videos/match.mp4
"""

import argparse
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from . import realism, scene
from .gait import TrotController
from .player import Player
from .realism import (CMD_DROP, LOOK_AFTER, LOOK_YAW_RATE, NOISE, RECOVERY_TIME, STUCK_RADIUS, STUCK_TIME, VISION,
                      BallTracker, Conditions, ball_visible)

NOSE = {"go2": 0.33, "a2": 0.42}
NAMES = {"go2": "GO2", "a2": "A2"}


class Match:
    def __init__(self, home="go2", away="a2", seed=0, walker="scripted", players=("scripted", "scripted"),
                 cond: Conditions | None = None, realistic=True, vision="camera", decide_hz=None,
                 physics="fine", localise=True, detector=None):
        self.cond = cond or Conditions()
        # how often the hand-written player decides (None: every control step, 50 Hz)
        self.decide_dt = 1.0 / decide_hz if decide_hz else 0.0
        self.decide_timer = [0.0, 0.0]
        self.realistic = realistic
        # "fine": 1 ms steps, the walker sends torques (default, most accurate).
        # "train": the training env's settings (4 ms steps, the motor driver runs the PD loop).
        self.pd_mode = physics == "train"
        if self.pd_mode:
            from .rl.walk_env import WALK_CONFIGS
            gains = {k: (WALK_CONFIGS[k].kp, WALK_CONFIGS[k].kd) for k in (home, away)}
            self.m = scene.build(home, away, pd_gains=gains, timestep=WALK_CONFIGS[home].sim_dt,
                                 cond=self.cond)
        else:
            self.m = scene.build(home, away, cond=self.cond)
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.kinds = (home, away)
        if walker == "rl":
            from .rl_walker import RLWalker
            self.robots = [RLWalker(self.m, self.d, "home/", home, realistic=realistic, seed=seed),
                           RLWalker(self.m, self.d, "away/", away, realistic=realistic, seed=seed + 1)]
            for r in self.robots:
                r.pd_mode = self.pd_mode
        else:
            self.robots = [TrotController(self.m, self.d, "home/", home),
                           TrotController(self.m, self.d, "away/", away)]
        self.power = [realism.PowerTracker(self.m, "home/", home, self.cond),
                      realism.PowerTracker(self.m, "away/", away, self.cond)]
        # what each robot's camera saw, 50 Hz, for perception delay
        self.seen = deque(maxlen=50)
        self.track = BallTracker((1, 2), self.rng)   # each robot's belief about the ball
        # "camera": rendered camera images and a detector (vision.py); "model": the fast
        # view-cone model used in training (realism.ball_visible)
        self.vision = vision if realistic else "model"
        self.camera = None
        if self.vision == "camera":
            from .vision import CameraDetector
            from .ball_detector import WEIGHTS
            # the learned detector on camera images if it has been trained, else segmentation
            detector = detector or ("cnn" if WEIGHTS.exists() else "seg")
            self.camera = CameraDetector(self.m, self.d, ("home/", "away/"), self.rng, detector)
        self.down = [0.0, 0.0]                        # seconds left of a fall recovery
        speeds = [getattr(r, "wcfg", None) and r.wcfg.cmd_range[0][1] * 0.9 or r.cfg.max_v[0]
                  for r in self.robots]
        self.players = [Player(attack_dir=+1, nose=NOSE[home], max_speed=speeds[0]),
                        Player(attack_dir=-1, nose=NOSE[away], max_speed=speeds[1])]
        self.player_kinds = tuple(players)
        for i, kind in enumerate(players):
            if kind == "rl":
                from .rl_player import RLPlayer
                self.players[i] = RLPlayer(side=i)
        self.goals = []           # (time, scorer index)
        self.falls = 0
        self.ball_q = self.m.jnt_qposadr[self.m.joint("ball").id]
        self.ball_v = self.m.jnt_dofadr[self.m.joint("ball").id]
        self.score = [0, 0]
        self.time = 0.0
        self.pause = 0.0          # seconds left of the post-goal celebration
        self.banner = None
        self.stuck_timer = 0.0
        # self-localisation from lidar, leg odometry and the goal colours (localization.py);
        # without it each robot is told its true position (with small noise)
        self.loc = None
        if self.realistic and localise:
            from .localization import Localizer
            self.loc = Localizer(self.m, self.d, self.robots, self.kinds, ("home/", "away/"), self.rng)
            if self.camera is not None:
                self.camera.on_goal = self.loc.add_goal_sighting
        self.kickoff()

    # ---- game flow ------------------------------------------------------
    def kickoff(self):
        L = scene.HALF_LENGTH
        self.robots[0].reset(-L * 0.45, self.rng.uniform(-0.6, 0.6), 0.0)
        self.robots[1].reset(L * 0.45, self.rng.uniform(-0.6, 0.6), np.pi)
        self.place_ball([0.0, self.rng.uniform(-0.3, 0.3)])
        self.track.reset(slice(None), self.ball()[0][:2])
        self.down = [0.0, 0.0]
        if getattr(self, "loc", None) is not None:
            self.loc.kickoff()          # game controller: "you have been placed in your half"
        for p in self.players:
            if p.mode != "rl":
                p.mode = "approach"
        mujoco.mj_forward(self.m, self.d)

    def place_ball(self, xy):
        q = self.d.qpos
        q[self.ball_q:self.ball_q + 3] = [xy[0], xy[1], scene.BALL_RADIUS]
        q[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        self.d.qvel[self.ball_v:self.ball_v + 6] = 0

    def ball(self):
        return (self.d.qpos[self.ball_q:self.ball_q + 3].copy(),
                self.d.qvel[self.ball_v:self.ball_v + 3].copy())

    def check_goal(self):
        (x, y, _), _ = self.ball()
        if abs(y) < scene.GOAL_HALF_WIDTH and abs(x) > scene.HALF_LENGTH + scene.BALL_RADIUS:
            scorer = 0 if x > 0 else 1
            self.score[scorer] += 1
            self.goals.append((round(self.time, 1), scorer))
            self.pause = 2.0
            self.banner = f"GOAL  {NAMES[self.kinds[scorer]]}!"
            return True
        return False

    def _snapshot(self):
        ball, bvel = self.ball()
        robots = []
        for r in self.robots:
            x, y, yaw = r.pose()
            v, _ = r.base_vel()
            c, s = np.cos(yaw), np.sin(yaw)
            robots.append((np.array([x, y, yaw]), np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])))
        self.seen.append((ball[:2].copy(), bvel[:2].copy(), robots))

    def perceived(self, side):
        """What robot `side` knows: its own pose (localisation noise), and the ball and the
        opponent as its camera saw them perception_delay ago, with detection noise.
        Returns (own xyyaw, ball xy, ball vel xy, opp xyyaw, opp vel xy), world frame."""
        if not self.seen:
            self._snapshot()
        own = np.array(self.robots[side].pose())
        if not self.realistic:
            ball, bvel, robots = self.seen[-1]
            return own, ball, bvel, robots[1 - side][0], robots[1 - side][1]
        ball, bvel = self.track.pos[0, side], self.track.vel[0, side]
        if self.loc is not None:          # its own estimates, from lidar, odometry and camera
            opp, opp_v = self.loc.opponent(side)
            return self.loc.pose(side), ball, bvel, opp, opp_v
        _, _, robots = self._delayed()
        g = self.rng.normal
        own = own + np.array([g(0, NOISE.self_pos), g(0, NOISE.self_pos), g(0, NOISE.self_yaw)])
        opp, opp_v = robots[1 - side]
        ball, bvel = self.track.pos[0, side], self.track.vel[0, side]
        return (own, ball, bvel,
                opp + np.array([g(0, NOISE.opp_pos), g(0, NOISE.opp_pos), g(0, NOISE.opp_yaw)]),
                opp_v + g(0, NOISE.ball_vel, 2))

    def _model_goal_sightings(self, dt):
        """Without rendered cameras: each robot sees a goal net when it is in the camera's view."""
        self._goal_timer = getattr(self, "_goal_timer", 0.0) - dt
        if self._goal_timer > 0:
            return
        self._goal_timer += 1.0 / 15
        for r in range(2):
            x, y, yaw = self.robots[r].pose()
            for sign in (-1, 1):
                gx = sign * (scene.HALF_LENGTH + scene.GOAL_DEPTH / 2)
                b = (np.arctan2(-y, gx - x) - yaw + np.pi) % (2 * np.pi) - np.pi
                if abs(b) < VISION.cam_fov / 2 - 0.1 and self.rng.random() < 0.9:
                    self.loc.add_goal_sighting(r, sign, float(b))

    def _delayed(self):
        lag = int(round(NOISE.perception_delay * 50))
        return self.seen[max(0, len(self.seen) - 1 - lag)]

    def _update_vision(self, dt):
        """Each robot's front camera looks at the scene as it was perception_delay ago."""
        ball, bvel, robots = self._delayed()
        decel = self.cond.rolling_decel
        for s in (0, 1):
            (own, _), (opp, _) = robots[s], robots[1 - s]
            kind_o = 0 if self.kinds[1 - s] == "go2" else 1
            kind_s = 0 if self.kinds[s] == "go2" else 1
            vis, dist = ball_visible(own[None, :2], own[None, 2], ball[None], opp[None, :2],
                                     np.array([VISION.body_r[kind_o]]), VISION.blind[kind_s], self.rng)
            b, bv = ball, bvel
            if self.loc is not None:      # seen relative to the robot: in its believed frame
                b, bv = self.loc.to_belief(s, ball, bvel)
            self.track.update(vis, dist, b[None], bv[None], dt, decel, side=s)

    def step_control(self, dt):
        """Called at the player rate: decide velocity commands."""
        self._snapshot()
        if self.loc is not None:
            self.loc.step(dt)
            if self.camera is None:
                self._model_goal_sightings(dt)
        if self.camera is not None:
            dets = self.camera.step(self.time, dt, self.ball()[0])
            for s, det in enumerate(dets):
                if det is None:
                    self.track.predict(dt, self.cond.rolling_decel, s)
                elif det[0]:
                    p, v = det[1], det[2]
                    if self.loc is not None:
                        p, v = self.loc.to_belief(s, p, v)
                    self.track.detection(s, True, p, v)
                else:
                    self.track.predict(dt, self.cond.rolling_decel, s)
                    self.track.detection(s, False)
        elif self.realistic:
            self._update_vision(dt)
        for i, (robot, player) in enumerate(zip(self.robots, self.players)):
            if self.pause > 0 or self.down[i] > 0:     # celebrating, or getting up after a fall
                robot.set_command(0, 0, 0)
                continue
            if self.realistic and not hasattr(player, "act_match") and self.track.since[0, i] > LOOK_AFTER["scripted"]:
                robot.set_command(0, 0, LOOK_YAW_RATE)  # hand-written player lost the ball: look around
                continue
            if self.realistic and self.rng.random() < CMD_DROP:
                continue                               # command lost on the way: walker keeps the last
            if hasattr(player, "act_match"):
                robot.set_command(*player.act_match(self, dt))
                continue
            self.decide_timer[i] -= dt
            if self.decide_timer[i] > 0:
                continue                               # keep the last command
            self.decide_timer[i] += self.decide_dt
            own, ball, bvel, other, _ = self.perceived(i)
            other_drib = self.players[1 - i].mode == "dribble"
            ball3 = np.array([ball[0], ball[1], scene.BALL_RADIUS])
            robot.set_command(*player.act(tuple(own), ball3, np.append(bvel, 0.0), tuple(other), other_drib))

    def run(self, seconds, on_frame=None, fps=30, control_hz=50):
        dt = self.m.opt.timestep
        steps_per_ctrl = int(round(1 / (control_hz * dt)))
        steps_per_frame = int(round(1 / (fps * dt)))
        n = int(seconds / dt)
        last_ball = self.ball()[0][:2]
        for k in range(n):
            if k % steps_per_ctrl == 0:
                self.step_control(steps_per_ctrl * dt)
            for robot, pw in zip(self.robots, self.power):
                robot.step(dt)
                if not self.pd_mode:
                    pw.limit(self.d)
            mujoco.mj_step(self.m, self.d)
            for pw in self.power:
                pw.step(self.m, self.d, dt)
            self.time += dt

            if self.pause > 0:
                self.pause -= dt
                if self.pause <= 0:
                    self.banner = None
                    self.kickoff()
            else:
                self.check_goal()
                # referee: stand up a fallen robot, re-drop a ball stuck in a corner
                for i, robot in enumerate(self.robots):
                    self.down[i] = max(self.down[i] - dt, 0.0)
                    lying = getattr(robot, "limp", False)
                    if lying and self.down[i] <= 0:
                        x, y, yaw = robot.pose()        # recovery stand done: up again
                        robot.limp = False
                        robot.reset(x, y, yaw)
                    elif not lying and robot.fallen():
                        self.falls += 1
                        if self.realistic:
                            # it lies where it fell (in the way of the ball and the other
                            # robot) while it runs its recovery stand
                            self.down[i] = RECOVERY_TIME
                            robot.limp = True
                        else:
                            x, y, yaw = robot.pose()
                            robot.reset(x, y, yaw)
                if k % steps_per_ctrl == 0:
                    b = self.ball()[0][:2]
                    if np.linalg.norm(b - last_ball) > STUCK_RADIUS:
                        last_ball = b                  # the ball got away: start a new window
                        self.stuck_timer = 0.0
                    else:
                        self.stuck_timer += steps_per_ctrl * dt
                    bz = self.ball()[0]
                    out = (abs(bz[0]) > scene.HALF_LENGTH + scene.GOAL_DEPTH + 0.2
                           or abs(bz[1]) > scene.HALF_WIDTH + 0.2 or bz[2] > 1.5)
                    if self.stuck_timer > STUCK_TIME or out:
                        self.place_ball([0.0, self.rng.uniform(-0.5, 0.5)])
                        last_ball = self.ball()[0][:2]
                        self.stuck_timer = 0.0
            if on_frame is not None and k % steps_per_frame == 0:
                on_frame(self)


class Recorder:
    """Renders frames with a camera that follows the play, plus a scoreboard."""

    def __init__(self, match: Match, width=1280, height=720):
        from PIL import ImageFont

        self.r = mujoco.Renderer(match.m, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 90.0, -38.0, 7.6
        self.look = np.array([0.0, 0.0, 0.2])
        self.frames = []
        try:
            self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
            self.big = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 80)
            self.small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        except OSError:
            self.font = ImageFont.load_default(size=34)
            self.big = ImageFont.load_default(size=80)
            self.small = ImageFont.load_default(size=22)

    def __call__(self, match: Match):
        from PIL import Image, ImageDraw

        ball = match.ball()[0]
        robots = np.array([r.pose()[:2] for r in match.robots])
        focus = 0.6 * ball[:2] + 0.2 * robots.sum(0)
        focus[0] = np.clip(focus[0], -1.7, 1.7)
        focus[1] = np.clip(focus[1], -0.8, 0.8) + 0.3
        self.look[:2] += 0.04 * (focus - self.look[:2])
        self.cam.lookat[:] = self.look
        self.r.update_scene(match.d, self.cam)
        if match.loc is not None:
            # where each robot believes it is: a ring and a heading line in its team colour
            sc = self.r.scene
            for i, colour in enumerate((scene.TEAM_COLOURS["blue"], scene.TEAM_COLOURS["red"])):
                x, y, yaw = match.loc.pose(i)
                if sc.ngeom + 2 > sc.maxgeom:
                    break
                rgba = np.array(colour[:3] + [0.8], np.float32)
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    np.array([0.32, 0.004, 0.0]), np.array([x, y, 0.012]),
                                    np.eye(3).ravel(), rgba * np.array([1, 1, 1, 0.45], np.float32))
                sc.ngeom += 1
                c, s_ = np.cos(yaw), np.sin(yaw)
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                                    np.array([0.22, 0.025, 0.006]), np.array([x + 0.22 * c, y + 0.22 * s_, 0.016]),
                                    np.array([c, -s_, 0, s_, c, 0, 0, 0, 1.0]), rgba)
                sc.ngeom += 1
        img = Image.fromarray(self.r.render())
        draw = ImageDraw.Draw(img)
        h, a = (NAMES[k] for k in match.kinds)
        text = f"{h}  {match.score[0]} - {match.score[1]}  {a}"
        tw = draw.textlength(text, font=self.font)
        x0 = (img.width - tw) / 2
        draw.rounded_rectangle([x0 - 70, 14, x0 + tw + 70, 66], 12, fill=(15, 18, 25))
        draw.ellipse([x0 - 52, 28, x0 - 28, 52], fill=(40, 100, 240))
        draw.ellipse([x0 + tw + 28, 28, x0 + tw + 52, 52], fill=(240, 50, 40))
        draw.text((x0, 22), text, font=self.font, fill=(255, 255, 255))
        sub = "  vs  ".join(("RL player" if p == "rl" else "scripted player") for p in match.player_kinds)
        sw = draw.textlength(sub, font=self.small)
        draw.text(((img.width - sw) / 2, 72), sub, font=self.small, fill=(255, 255, 255),
                  stroke_width=2, stroke_fill=(0, 0, 0))
        if match.loc is not None:
            note = "rings: where each robot thinks it is (lidar, leg odometry, goal colours)"
            nw = draw.textlength(note, font=self.small)
            draw.text(((img.width - nw) / 2, 98), note, font=self.small, fill=(255, 255, 255),
                      stroke_width=2, stroke_fill=(0, 0, 0))
        mins, secs = divmod(int(match.time), 60)
        draw.text((24, 22), f"{mins}:{secs:02d}", font=self.font, fill=(255, 255, 255),
                  stroke_width=3, stroke_fill=(0, 0, 0))
        for i, (pw, xs) in enumerate(zip(match.power, (24, img.width - 24))):
            t = pw.temps(match.d).max()
            line = f"{NAMES[match.kinds[i]]}  battery {pw.soc:.0%}  motors {t:.0f} C"
            lw = draw.textlength(line, font=self.small)
            draw.text((xs if i == 0 else xs - lw, img.height - 40), line, font=self.small,
                      fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        c = match.cond
        wx = (f"{c.air_temp:.0f} C  {c.surface}{' (wet)' if c.wet else ''}  wind {np.hypot(*c.wind):.1f} m/s")
        ww = draw.textlength(wx, font=self.small)
        draw.text(((img.width - ww) / 2, img.height - 40), wx, font=self.small, fill=(255, 255, 255),
                  stroke_width=2, stroke_fill=(0, 0, 0))
        if match.banner:
            bw = draw.textlength(match.banner, font=self.big)
            draw.text(((img.width - bw) / 2, img.height * 0.4), match.banner, font=self.big,
                      fill=(255, 230, 60), stroke_width=5, stroke_fill=(0, 0, 0))
        self.frames.append(np.asarray(img))

    def save(self, path, fps=30):
        import imageio.v2 as imageio

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=fps, codec="libx264", quality=8,
                        macro_block_size=8)


def main():
    ap = argparse.ArgumentParser(description="Robot dog football: Go2 vs A2 in MuJoCo")
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--home-player", default="scripted", choices=["rl", "scripted"])
    ap.add_argument("--away-player", default="scripted", choices=["rl", "scripted"])
    ap.add_argument("--walker", default="rl", choices=["rl", "scripted"],
                    help="rl: trained walking policies in policies/, scripted: hand-written trot")
    ap.add_argument("--home", default="go2", choices=["go2", "a2"])
    ap.add_argument("--away", default="a2", choices=["go2", "a2"])
    ap.add_argument("--out", default="videos/match.mp4", help="video path, or '' for no video")
    ap.add_argument("--view", action="store_true", help="open the interactive viewer (macOS: run with mjpython)")
    ap.add_argument("--temp", type=float, default=20.0, help="air temperature, C")
    ap.add_argument("--pressure", type=float, default=1013.25, help="air pressure, hPa (altitude)")
    ap.add_argument("--wind", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"), help="wind, m/s")
    ap.add_argument("--surface", default="turf", choices=list(realism.SURFACES))
    ap.add_argument("--battery", type=float, nargs=2, default=(0.9, 0.9), metavar=("HOME", "AWAY"),
                    help="starting battery charge, 0 to 1")
    ap.add_argument("--wet", action="store_true", help="rain: less grip, ball skids and soaks up water")
    ap.add_argument("--ball-pressure", type=float, default=0.8, help="ball inflation, bar (0.6 to 1.1 legal)")
    ap.add_argument("--vision", default="camera", choices=["camera", "model"],
                    help="camera: rendered images and a ball detector; model: the fast view-cone model")
    ap.add_argument("--ideal", action="store_true", help="no sensor noise, delays or perception limits")
    args = ap.parse_args()

    cond = Conditions(air_temp=args.temp, pressure=args.pressure * 100, wind=tuple(args.wind),
                      surface=args.surface, soc={args.home: args.battery[0], args.away: args.battery[1]},
                      wet=args.wet, ball_inflation=args.ball_pressure * 1e5, seed=args.seed)
    if args.home == args.away:
        cond.soc = {args.home: min(args.battery)}
    match = Match(args.home, args.away, args.seed, args.walker, (args.home_player, args.away_player),
                  cond=cond, realistic=not args.ideal, vision=args.vision)
    if args.view:
        import time

        import mujoco.viewer

        with mujoco.viewer.launch_passive(match.m, match.d) as v:
            while v.is_running():
                t0 = time.time()
                match.run(1 / 30)
                v.sync()
                time.sleep(max(0, 1 / 30 - (time.time() - t0)))
        return
    rec = Recorder(match) if args.out else None
    match.run(args.seconds, on_frame=rec)
    print(f"final score {NAMES[args.home]} {match.score[0]} - {match.score[1]} {NAMES[args.away]}"
          f"  goals {match.goals}  falls {match.falls}")
    for k, pw in zip((args.home, args.away), match.power):
        print(f"{NAMES[k]}: {pw.summary(match.d)}")
    if rec:
        rec.save(args.out)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
