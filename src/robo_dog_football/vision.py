"""Camera-based ball detection, as the real robots would do it.

Each robot has a front camera on its head (Go2: 120 degree wide-angle; the A2 is assumed the
same). Every frame:

1. MuJoCo renders the camera view. The segmentation image (which object each pixel shows)
   stands in for a trained ball detector such as YOLO: the ball is found only where it is
   actually visible, so it can be cut off at the image edge or partly hidden by the other
   robot.
2. Small balls are often missed: the detection rate falls from 100 % at 12 px wide to 0 at
   4 px (EST, typical for small-object detectors), and the centre jitters by about a pixel.
3. The ball's position comes from casting a ray from the camera through the ball's image
   centre onto the plane at ball-centre height. The camera's tilt is only known as well as
   the IMU knows it (0.5 degree error, EST), and the bumps and drainage crown make the flat
   ground assumption wrong, so far balls are placed less accurately, as on a real robot.
4. Results arrive perception_delay later. Ball velocity comes from differencing detections.
"""

import collections

import mujoco
import numpy as np

from .realism import FRAME_DROP, NOISE, PERCEPTION_DELAY_RANGE, VISION
from .scene import BALL_RADIUS

FPS = 15.0                 # detections per second (EST; the Go2 camera runs at 30 fps)
WIDTH, HEIGHT = 640, 360   # rendered at half the Go2 camera's 1280x720, scaled below
FULL_WIDTH = 1280
TILT_ERR = np.deg2rad(0.5)  # camera orientation error from the IMU, rad
MIN_PX, FULL_PX = 4.0, 12.0  # detection rate 0 below MIN_PX wide, 1 above FULL_PX (at 1280 px)


def fovy(hfov=VISION.cam_fov, aspect=WIDTH / HEIGHT):
    """MuJoCo's vertical field of view (degrees) for a horizontal field of view."""
    return float(np.rad2deg(2 * np.arctan(np.tan(hfov / 2) / aspect)))


class CameraDetector:
    def __init__(self, model, data, prefixes, rng, detector="seg"):
        self.m, self.d = model, data
        self.rng = rng
        # "cnn": the learned detector on degraded RGB images (ball_detector.py);
        # "seg": MuJoCo's segmentation image (a perfect detector, for comparison)
        self.cnn = None
        if detector == "cnn":
            from .ball_detector import Detector, set_lighting
            set_lighting(model, rng)
            self.cnn = Detector()
            self.rgb_renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.renderer.enable_segmentation_rendering()
        self.cams = [model.camera(f"{p}front_cam").id for p in prefixes]
        self.ball_geoms = np.array([i for i in range(model.ngeom)
                                    if model.geom_bodyid[i] == model.body("ball").id])
        fy = (HEIGHT / 2) / np.tan(np.deg2rad(model.cam_fovy[self.cams[0]]) / 2)
        self.f = fy                       # square pixels
        self.scale = FULL_WIDTH / WIDTH   # pixels at the real camera's resolution
        self.timer = 0.0
        self.queue = collections.deque()  # (time ready, robot, position or None)
        self.last = [None, None]          # last detection per robot (time, xy) for velocity
        self.vel = [np.zeros(2), np.zeros(2)]
        self.stats = []                   # (robot, distance, error) of each detection
        # goal nets, by colour: blue goal at x = -L (sign -1), red goal at x = +L (sign +1)
        rgba = model.geom_rgba
        nets = [i for i in range(model.ngeom) if model.geom_bodyid[i] == 0 and abs(rgba[i, 3] - 0.35) < 0.01]
        self.nets = {-1: np.array([i for i in nets if rgba[i, 2] > rgba[i, 0]]),
                     +1: np.array([i for i in nets if rgba[i, 0] > rgba[i, 2]])}
        self.on_goal = None               # callback(robot, colour sign, bearing) for localisation

    def _detect(self, r, true_ball):
        m, d = self.m, self.d
        self.renderer.update_scene(d, camera=self.cams[r])
        if self.cnn is not None:
            return self._detect_cnn(r, true_ball)
        seg = self.renderer.render()
        is_geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        if self.on_goal is not None:
            # a goal net seen in the image (found by its colour on a real robot): its bearing
            for sign, ids in self.nets.items():
                nm = is_geom & np.isin(seg[..., 0], ids)
                if nm.sum() > 150:
                    u = np.nonzero(nm)[1].mean()
                    self.on_goal(r, sign, float(-np.arctan((u - WIDTH / 2) / self.f)))
        mask = is_geom & np.isin(seg[..., 0], self.ball_geoms)
        n = mask.sum()
        if n == 0:
            return None
        width = 2 * np.sqrt(n / np.pi) * self.scale
        p_det = np.clip((width - MIN_PX) / (FULL_PX - MIN_PX), 0, 1)
        if self.rng.random() > p_det:
            return None
        vs, us = np.nonzero(mask)
        u = us.mean() + self.rng.normal(0, 0.7) / self.scale
        v = vs.mean() + self.rng.normal(0, 0.7) / self.scale
        # ray in the camera frame (x right, y up, looking along -z)
        ray = np.array([(u - WIDTH / 2) / self.f, -(v - HEIGHT / 2) / self.f, -1.0])
        rot = d.cam_xmat[self.cams[r]].reshape(3, 3)
        # orientation error from the IMU: small random tilt about the camera's x and y axes
        ex, ey = self.rng.normal(0, TILT_ERR, 2)
        tilt = np.array([[1, 0, ey], [0, 1, -ex], [-ey, ex, 1]])
        w = rot @ tilt @ ray
        o = d.cam_xpos[self.cams[r]]
        if w[2] >= -1e-6:
            return None                    # at or above the horizon: no ground point
        t = (BALL_RADIUS - o[2]) / w[2]
        p = (o + t * w)[:2]
        self.stats.append((r, float(np.linalg.norm(true_ball[:2] - o[:2])),
                           float(np.linalg.norm(p - true_ball[:2]))))
        return p

    def _detect_cnn(self, r, true_ball):
        from .ball_detector import degrade
        m, d = self.m, self.d
        cam = self.cams[r]
        self.rgb_renderer.update_scene(d, camera=cam)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_CAMERA, cam, vel, 1)
        rgb = degrade(self.rgb_renderer.render(), self.rng, vel[1] * 0.01 * self.f)
        if self.on_goal is not None:
            # goal nets found by colour (the robots' jerseys can fool it, as on a real robot)
            x = rgb.astype(np.int16)
            R, G, B = x[..., 0], x[..., 1], x[..., 2]
            for sign, nm in ((-1, (B > R + 40) & (B > G + 20)), (1, (R > G + 60) & (R > B + 60))):
                if nm.sum() > 400:
                    u = np.nonzero(nm)[1].mean()
                    self.on_goal(r, sign, float(-np.arctan((u - WIDTH / 2) / self.f)))
        det = self.cnn(rgb)
        if det is None:
            return None
        u, v, _ = det
        ray = np.array([(u - WIDTH / 2) / self.f, -(v - HEIGHT / 2) / self.f, -1.0])
        rot = d.cam_xmat[cam].reshape(3, 3)
        ex, ey = self.rng.normal(0, TILT_ERR, 2)
        w = rot @ np.array([[1, 0, ey], [0, 1, -ex], [-ey, ex, 1]]) @ ray
        o = d.cam_xpos[cam]
        if w[2] >= -1e-6:
            return None
        p = (o + (BALL_RADIUS - o[2]) / w[2] * w)[:2]
        self.stats.append((r, float(np.linalg.norm(true_ball[:2] - o[:2])),
                           float(np.linalg.norm(p - true_ball[:2]))))
        return p

    def step(self, time, dt, true_ball):
        """Call every control step. Returns per robot: (seen, xy, vel) for detections that
        arrive now, or None."""
        self.timer -= dt
        if self.timer <= 0:
            self.timer += 1.0 / FPS
            for r in range(2):
                if self.rng.random() < FRAME_DROP:
                    continue                   # frame lost on the robot's computer
                delay = self.rng.uniform(*PERCEPTION_DELAY_RANGE)
                self.queue.append((time + delay, r, time, self._detect(r, true_ball)))
        out = [None, None]
        self.queue = collections.deque(sorted(self.queue, key=lambda q: q[0]))
        while self.queue and self.queue[0][0] <= time:
            _, r, t_cap, p = self.queue.popleft()
            if p is None:
                out[r] = (False, None, None)
                continue
            if self.last[r] is not None and 0 < t_cap - self.last[r][0] < 0.5:
                v = (p - self.last[r][1]) / (t_cap - self.last[r][0])
                self.vel[r] = 0.5 * self.vel[r] + 0.5 * v
            else:
                self.vel[r] = np.zeros(2)
            self.last[r] = (t_cap, p)
            out[r] = (True, p, self.vel[r].copy())
        return out


def add_cameras(child_spec, kind):
    """Front camera on the robot's head, tilted 10 degrees down."""
    pos = {"go2": [0.32, 0.0, 0.05], "a2": [0.40, 0.0, 0.10]}[kind]
    th = np.deg2rad(10.0)
    root = child_spec.worldbody.first_body()
    root.add_camera(name="front_cam", pos=pos, fovy=fovy(),
                    xyaxes=[0, -1, 0, np.sin(th), 0, np.cos(th)])
