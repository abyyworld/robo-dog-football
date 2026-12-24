"""Real-world physics for the match: motors, battery, heat, air, pitch surface and ball.

Every number here is taken from a datasheet, paper or measurement where one exists; the
sources are listed in docs/details.md ("Realism"). Numbers marked EST are engineering estimates
where no public figure exists.

What is modelled
- Motors: MuJoCo's DC motor actuator. Torque is capped by the current limit (peak torque)
  and by back-EMF against the battery voltage, which gives a real torque-speed curve: full
  torque at low speed, falling to zero at the no-load speed. Winding temperature is a
  first-order thermal state per motor, with the ambient air temperature as the sink.
- Battery: open-circuit voltage falls with state of charge and the cold; internal resistance
  rises in the cold. The voltage the motors see sets their top speed.
- Energy: electrical power per joint is copper loss + mechanical power (R I^2 + tau w), plus
  the robot's idle draw (computer, sensors, drivers). Regenerated power is only partly
  recovered.
- Air: density from temperature and pressure (ideal gas) drives aerodynamic drag on the ball
  (and the robots) through MuJoCo's fluid model; wind is a uniform air velocity.
- Pitch: foot friction, ball rolling resistance and ball bounce per surface.
- Ball: size 5 mass and radius; bounce depends on inflation pressure, which follows the air
  temperature (gas law).
- Sensors and delay: IMU and joint encoder noise and a control delay, as used for
  sim-to-real transfer on Unitree robots.
"""

from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

G = 9.81
R_AIR = 287.05            # J/(kg K), dry air
P_SEA = 101325.0          # Pa
MU_AIR_20C = 1.81e-5      # Pa s, dynamic viscosity of air at 20 C


# ---------------------------------------------------------------------------
# Motors (joint-referred: torque and speed at the joint, after the gearbox)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Motor:
    peak_torque: float      # N m at the joint (driver current limit)
    no_load_speed: float    # rad/s at the joint at nominal_voltage
    nominal_voltage: float  # V
    resistance: float       # ohm, joint-referred DC-equivalent winding resistance
    thermal_r: float        # K/W, winding to ambient
    thermal_c: float        # J/K, motor heat capacity
    max_temp: float         # C, driver starts derating here
    cutoff_temp: float      # C, driver cuts torque (robot stops)

    @property
    def k(self):            # N m/A (= V s/rad), joint-referred motor constant
        return self.nominal_voltage / self.no_load_speed


# Go2: peak torque and joint speed limits from Unitree's URDF (hip/thigh 23.7 N m, 30.1 rad/s;
# calf 45.43 N m, 15.70 rad/s behind an extra 1.92:1 knee reduction). GO-M8010-6 motor:
# 30 rad/s at 24 V, 530 g. Resistance from a Go2 motor teardown (simplexitypd.com): line
# resistance 0.44 ohm, Kt 0.26 N m/A at the rotor, 6.33:1 gearbox. Copper loss
# 1.5 R_phase I_q^2 expressed with this joint-referred K gives R = 0.077 ohm.
# Thermal: about 0.5 kg of motor (C about 450 J/K, EST); the robot stops near 85 C
# (Go2-W runs, arXiv 2606.21387); derating from 75 C is EST.
GO2_R = 0.077
# A2 winding data is not published. EST: motor constant (torque per sqrt(copper watt)) scaled
# from the Go2 motor by (peak torque ratio)^0.7, giving R = 0.066 ohm.
A2_R = 0.066
MOTORS = {
    "go2": {
        "hip": Motor(23.7, 30.1, 24.0, GO2_R, 2.4, 450.0, 75.0, 85.0),
        "thigh": Motor(23.7, 30.1, 24.0, GO2_R, 2.4, 450.0, 75.0, 85.0),
        "calf": Motor(45.43, 15.70, 24.0, GO2_R, 2.4, 450.0, 75.0, 85.0),
    },
    # A2: limits from Unitree's A2 URDF (hip/thigh 120 N m, 22.0 rad/s; calf 180 N m,
    # 14.67 rad/s), rated at the 50.4 V pack voltage (EST).
    # Thermal values are EST (larger motors).
    "a2": {
        "hip": Motor(120.0, 22.0, 50.4, A2_R, 1.2, 1100.0, 75.0, 85.0),
        "thigh": Motor(120.0, 22.0, 50.4, A2_R, 1.2, 1100.0, 75.0, 85.0),
        "calf": Motor(180.0, 14.67, 50.4, A2_R, 1.2, 1100.0, 75.0, 85.0),
    },
}

# Joint losses and rotor inertia. Go2: Unitree's own MuJoCo model (damping 0.1, dry friction
# 0.2 N m) and RL repo (armature 0.01 hip/thigh, 0.02 calf); MuJoCo Menagerie's damping of
# 2.0 is 20x higher. A2: Unitree's model as shipped in assets/a2.
JOINTS = {
    "go2": {"hip": (0.1, 0.2, 0.01), "thigh": (0.1, 0.2, 0.01), "calf": (0.1, 0.2, 0.02)},
}
# Official A2 mass is about 42 kg with batteries; the model sums to 40.07 kg.
EXTRA_BASE_MASS = {"go2": 0.0, "a2": 1.93}


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Battery:
    v_full: float           # V, open circuit at 100 %
    v_empty: float          # V, open circuit at cut-off
    capacity_wh: float
    r_internal: float       # ohm at 25 C
    idle_power: float       # W, computer + sensors + drivers while standing
    regen_eff: float = 0.3  # share of negative (braking) power returned to the pack

    def ocv(self, soc, temp_c=25.0):
        """Open-circuit voltage: roughly linear in the middle of a Li-ion curve, with a
        small drop in the cold."""
        soc = np.clip(soc, 0.0, 1.0)
        v = self.v_empty + (self.v_full - self.v_empty) * (0.15 + 0.85 * soc ** 0.8)
        return v - 0.002 * max(0.0, 25.0 - temp_c) * (self.v_full / 4.2 / 8)

    def resistance(self, temp_c=25.0):
        """Internal resistance roughly doubles from 25 C to 0 C (Arrhenius-like)."""
        return self.r_internal * np.exp(0.028 * max(0.0, 25.0 - temp_c))


# Go2 standard pack: 29.6 V rated, 33.6 V full, 236.8 Wh, 28 V lower bound (unitree.com/go2).
# A2: 50.4 V, two packs 907.2 Wh (unitree.com/a2); 58.8 V full / 42 V empty assume 14S Li-ion.
# Internal resistance and idle draw (computer, sensors, drivers) are EST.
BATTERIES = {
    "go2": Battery(v_full=33.6, v_empty=28.0, capacity_wh=236.8, r_internal=0.1, idle_power=60.0),
    "a2": Battery(v_full=58.8, v_empty=42.0, capacity_wh=907.2, r_internal=0.08, idle_power=70.0),
}


# ---------------------------------------------------------------------------
# Pitch surfaces and the ball
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Surface:
    foot_friction: float    # Coulomb friction, rubber foot on the surface
    ball_rolling_decel: float  # m/s^2, ball rolling on the surface (no air)
    ball_restitution: float    # bounce of a correctly inflated ball dropped on the surface
    bumps: float = 0.0      # m, std of ground height (smooth bumps about 0.5 m across)
    sink: float = 0.0005    # m, how far a standing robot's foot presses into the surface
    crown: float = 0.0      # drainage fall from the centre line to the touchlines (1/100 = 0.01)
    divots: float = 0.0     # small pits per m^2 (6 to 10 cm across, 1 to 3 cm deep)


# Ball roll: FIFA turf test, 4 to 10 m from a 1 m ramp (3.2 m/s) gives 0.5 to 1.3 m/s^2;
# natural grass uses the same band but varies more. Bounce: FIFA turf 0.6 to 1.0 m rebound
# from 2 m (e 0.55 to 0.71). Indoor: ball on steel e 0.82 to 0.88 (FIFA ball test) as the
# hard-floor proxy; indoor roll and all foot frictions on these surfaces are EST (Go2 foot
# on tile measured 1.14, rubber on dry concrete 0.6 to 0.85).
# Give underfoot: FIFA tests turf with the Artificial Athlete, vertical deformation about 4 to
# 11 mm (about 8 mm typical); a robot foot is much lighter than the test mass, so the sink
# targets here are smaller (EST). Bumps: no published planarity figure found, EST: well kept
# turf is within a few mm, natural grass is lumpier.
# Drainage: outdoor pitches fall from the centre line to the sides, typically 1:200 to 1:100
# (EST from common pitch construction guidance). Divots and mud are EST.
SURFACES = {
    "turf": Surface(foot_friction=0.9, ball_rolling_decel=0.8, ball_restitution=0.63,
                    bumps=0.003, sink=0.004, crown=0.005),
    "grass": Surface(foot_friction=0.75, ball_rolling_decel=1.0, ball_restitution=0.6,
                     bumps=0.006, sink=0.006, crown=0.008, divots=0.3),
    "indoor": Surface(foot_friction=1.0, ball_rolling_decel=0.3, ball_restitution=0.8,
                      bumps=0.0, sink=0.0005),
    # a worn, muddy grass pitch: slippery, soft, the ball sticks and barely bounces
    "mud": Surface(foot_friction=0.45, ball_rolling_decel=2.0, ball_restitution=0.3,
                   bumps=0.01, sink=0.015, crown=0.008, divots=1.0),
}
SURFACE_ODDS = {"turf": 0.35, "grass": 0.35, "indoor": 0.2, "mud": 0.1}   # for training

# Rain: wet rubber grips less (rubber on concrete 0.6 to 0.85 dry, 0.45 to 0.75 wet, so about
# x0.8), a wet ball skids further on turf and bounces less, and soaks up some water (EST).
WET = dict(foot_friction=0.8, rolling=0.75, restitution=-0.05, ball_mass=1.05)


@dataclass(frozen=True)
class Ball:
    radius: float = 0.11          # m, size 5 (circumference 68 to 70 cm)
    mass: float = 0.43            # kg, size 5 (410 to 450 g)
    gauge_pressure: float = 0.8e5  # Pa at 20 C (0.6 to 1.1 bar allowed)
    drag_coef: float = 0.5        # below the drag crisis (about 14 m/s), Hong and Asai 2014


BALL = Ball()


# ---------------------------------------------------------------------------
# Sensors and delay (as used for sim-to-real on Unitree robots)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SensorNoise:
    ang_vel: float = 0.2       # rad/s, IMU gyro (std of uniform noise as in legged_gym)
    gravity: float = 0.05      # projected gravity vector
    joint_pos: float = 0.01    # rad
    joint_vel: float = 1.5     # rad/s
    ball_pos: float = 0.05     # m, camera ball detection
    ball_vel: float = 0.15     # m/s, from differencing detections
    opp_pos: float = 0.08      # m, opponent detection
    opp_yaw: float = 0.1       # rad
    self_pos: float = 0.03     # m, own localisation on the pitch
    self_yaw: float = 0.03     # rad
    perception_delay: float = 0.1  # s, camera to detection
    control_delay: tuple = (0.004, 0.032)  # s, policy output to motor (30 ms in walk-these-ways)


NOISE = SensorNoise()


@dataclass(frozen=True)
class Localisation:
    """Fast model of the full self-localisation and lidar opponent tracking (localization.py),
    used in training; fitted by scripts/calibrate_localization.py. Per robot kind (go2, a2)."""
    pos_sd: tuple = (0.03, 0.03)        # m per axis, own position, normal play
    yaw_sd: tuple = (0.01, 0.01)        # rad, own heading
    lost_rate: tuple = (0.5, 0.4)       # times per minute the estimate jumps off (over 0.5 m)
    lost_time: tuple = (0.2, 1.2)       # s, until it finds itself again
    settle_time: float = 0.5            # s after each kickoff placement before it knows where it is
    opp_sd: tuple = (0.22, 0.08)        # m per axis, the other robot's position, by the viewer's kind
    opp_yaw_sd: tuple = (1.5, 0.8)      # rad, the other robot's heading (a lidar slice of a robot
                                        # is nearly symmetric, so this is poor)
    opp_vel_sd: tuple = (0.38, 0.26)    # m/s


LOCALISATION = Localisation()

# Per-robot offsets that stay fixed during a match: joint encoder calibration (mjlab uses
# +/-0.015 rad) and gyro bias (EST).
ENCODER_BIAS = 0.015    # rad
GYRO_BIAS = 0.02        # rad/s
# Gearbox backlash: the encoder sits on the motor, before the planetary gearbox, so the joint
# angle it reports is off by up to half the backlash, in the direction of the load torque.
# Backlash of a small planetary stage about 0.2 deg at the output (EST).
BACKLASH = 0.0035       # rad

# A fallen robot runs Unitree's recovery stand before it can play again (EST, about 3 s).
RECOVERY_TIME = 3.0
# onboard computer and network (EST): camera-to-detection time varies frame to frame, some
# frames are dropped, and some velocity commands to the walking controller are lost
PERCEPTION_DELAY_RANGE = (0.06, 0.14)   # s
FRAME_DROP = 0.03
CMD_DROP = 0.01
# a robot that has not seen the ball for this long stops and turns on the spot to find it
LOOK_AFTER = {"scripted": 1.0, "rl": 2.0}
LOOK_YAW_RATE = 1.2        # rad/s
# referee: a ball that stays within STUCK_RADIUS for STUCK_TIME is dropped again at the centre
STUCK_RADIUS, STUCK_TIME = 0.3, 10.0


@dataclass(frozen=True)
class Vision:
    """What a robot can see. Ball: front camera only (Go2: 120 deg wide-angle, 1280x720; the
    A2 is assumed the same), up to cam_range, hidden behind the other robot, position noise
    growing with distance. Opponent: the 360 x 90 deg lidar (Go2 L1, 0.05 to 30 m; the A2 has
    front and rear lidars), so always seen on this pitch."""
    cam_fov: float = float(np.deg2rad(120.0))
    cam_range: float = 8.0           # m, EST: a 22 cm ball is about 17 px wide at 8 m
    # Fitted to the rendered-camera detector (scripts/calibrate_vision.py): per-axis position
    # error 0.5 cm + 1.86 cm x distance^2 (a 0.5 degree camera tilt error and uneven ground
    # throw far balls off), 97 % detection when in view, and a blind zone in front of the
    # feet under the camera's view (the ball is not seen closer than this ahead of the robot).
    ball_noise: float = 0.005        # m
    ball_noise_d2: float = 0.0186    # m per m^2 of distance
    detect_rate: float = 0.97
    blind: tuple = (0.45, 0.70)      # m ahead of the robot centre, Go2 / A2
    body_r: tuple = (0.18, 0.24)     # m, Go2 / A2 radius that hides the ball


VISION = Vision()


def ball_visible(own, yaw, ball, opp, opp_r, blind=0.0, rng=None):
    """Vectorised: can a robot at own (..., 2) facing yaw see the ball past the opponent at opp
    with radius opp_r, given its blind zone ahead of the feet? With rng, detections are also
    missed at the camera detector's rate. Returns (visible, distance)."""
    rel = ball - own
    d = np.linalg.norm(rel, axis=-1) + 1e-9
    ang = np.arctan2(rel[..., 1], rel[..., 0]) - yaw
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    ahead = d * np.cos(ang)
    in_view = (np.abs(ang) < VISION.cam_fov / 2) & (d < VISION.cam_range) & (ahead > blind)
    if rng is not None:
        in_view &= rng.random(np.shape(d)) < VISION.detect_rate
    ro = opp - own
    t = np.sum(ro * rel, -1) / d                    # opponent's distance along the sight line
    perp = np.abs(ro[..., 0] * rel[..., 1] - ro[..., 1] * rel[..., 0]) / d
    blocked = (t > 0) & (t < d - 0.1) & (perp < opp_r)
    return in_view & ~blocked, d


class BallTracker:
    """Each robot's belief about the ball. Seen: the noisy detection. Not seen: the last
    estimate keeps rolling and slowing down. Also tracks the time since it was last seen."""

    def __init__(self, shape, rng):
        self.rng = rng
        self.pos = np.zeros(tuple(shape) + (2,))
        self.vel = np.zeros(tuple(shape) + (2,))
        self.since = np.zeros(shape)
        self.seen = np.ones(shape, dtype=bool)

    def reset(self, idx, ball_xy):
        self.pos[idx] = ball_xy
        self.vel[idx] = 0
        self.since[idx] = 0
        self.seen[idx] = True

    def update(self, visible, dist, ball, bvel, dt, decel=0.8, side=None):
        """visible, dist: (n,); ball, bvel: (n, 2) as the camera saw them. side: update only
        trackers [:, side] (for (n, 2) trackers), else all."""
        sl = (slice(None),) if side is None else (slice(None), side)
        g = self.rng.normal
        sd = (VISION.ball_noise + VISION.ball_noise_d2 * dist ** 2)[..., None]
        meas = ball + g(0, 1, ball.shape) * sd
        mvel = bvel + g(0, 1, bvel.shape) * (NOISE.ball_vel + sd)
        pos, vel = self.pos[sl], self.vel[sl]
        sp = np.linalg.norm(vel, axis=-1, keepdims=True) + 1e-9
        dec = np.reshape(decel, (-1, 1)) if np.ndim(decel) else decel
        rolled = vel * np.clip(sp - dec * dt, 0, None) / sp
        self.pos[sl] = np.where(visible[..., None], meas, pos + vel * dt)
        self.vel[sl] = np.where(visible[..., None], mvel, rolled)
        self.since[sl] = np.where(visible, 0.0, self.since[sl] + dt)
        self.seen[sl] = visible

    def predict(self, dt, decel, side):
        """No new camera frame: roll the estimate on."""
        sl = (slice(None), side)
        vel = self.vel[sl]
        sp = np.linalg.norm(vel, axis=-1, keepdims=True) + 1e-9
        self.pos[sl] = self.pos[sl] + vel * dt
        self.vel[sl] = vel * np.clip(sp - decel * dt, 0, None) / sp
        self.since[sl] = self.since[sl] + dt

    def detection(self, side, seen, pos=None, vel=None):
        """A camera frame result for one robot (from vision.CameraDetector)."""
        sl = (slice(None), side)
        self.seen[sl] = seen
        if seen:
            self.pos[sl], self.vel[sl], self.since[sl] = pos, vel, 0.0

    def features(self):
        """(seen now, time since seen / 3 s capped at 1), appended to the player observation."""
        return np.stack([self.seen.astype(float), np.minimum(self.since / 3.0, 1.0)], -1)


# ---------------------------------------------------------------------------
# Match conditions
# ---------------------------------------------------------------------------
@dataclass
class Conditions:
    air_temp: float = 20.0          # C
    pressure: float = P_SEA         # Pa
    wind: tuple = (0.0, 0.0)        # m/s, world x and y
    surface: str = "turf"
    soc: dict = field(default_factory=lambda: {"go2": 0.9, "a2": 0.9})
    wet: bool = False
    ball_inflation: float = BALL.gauge_pressure   # Pa gauge, pumped at 20 C (0.6 to 1.1 bar legal)
    seed: int = 0                                 # for the ground bumps

    @property
    def foot_friction(self):
        return SURFACES[self.surface].foot_friction * (WET["foot_friction"] if self.wet else 1.0)

    @property
    def rolling_decel(self):
        return SURFACES[self.surface].ball_rolling_decel * (WET["rolling"] if self.wet else 1.0)

    @property
    def ball_mass(self):
        return BALL.mass * (WET["ball_mass"] if self.wet else 1.0)

    @property
    def air_density(self):
        return self.pressure / (R_AIR * (self.air_temp + 273.15))

    @property
    def air_viscosity(self):
        # Sutherland's law
        t = self.air_temp + 273.15
        return MU_AIR_20C * (t / 293.15) ** 1.5 * (293.15 + 110.4) / (t + 110.4)

    def battery_voltage(self, kind, current=0.0):
        b = BATTERIES[kind]
        return b.ocv(self.soc[kind], self.air_temp) - current * b.resistance(self.air_temp)

    def ball_gauge_pressure(self, inflated_at=20.0):
        """Gas law: a ball pumped to spec at inflated_at C, then taken to air_temp."""
        p_abs = (self.ball_inflation + P_SEA) * (self.air_temp + 273.15) / (inflated_at + 273.15)
        return p_abs - self.pressure

    def ball_restitution(self):
        """Bounce rises with inflation pressure (about +0.1 per bar, EST) and the cover gets
        stiffer and loses more energy in the cold: FIFA's 5 C test allows 125 cm rebound
        against 135 to 155 cm at 20 C at the same pressure, about -0.004 per K."""
        e0 = SURFACES[self.surface].ball_restitution
        dp = (self.ball_gauge_pressure() - BALL.gauge_pressure) / 1e5
        dt = float(np.clip(self.air_temp - 20.0, -25.0, 15.0))
        wet = WET["restitution"] if self.wet else 0.0
        return float(np.clip(e0 + 0.1 * dp + 0.004 * dt * (dt < 0) + wet, 0.3, 0.95))


def random_conditions(rng):
    return Conditions(
        air_temp=float(rng.uniform(0, 35)),
        pressure=float(rng.uniform(0.92, 1.03) * P_SEA),
        wind=tuple(rng.normal(0, 1.5, 2).tolist()),
        surface=str(rng.choice(list(SURFACE_ODDS), p=list(SURFACE_ODDS.values()))),
        soc={"go2": float(rng.uniform(0.2, 1.0)), "a2": float(rng.uniform(0.2, 1.0))},
        wet=bool(rng.random() < 0.25),
        ball_inflation=float(rng.uniform(0.6e5, 1.1e5)),
        seed=int(rng.integers(1 << 30)),
    )


# ---------------------------------------------------------------------------
# Applying it to MuJoCo specs
# ---------------------------------------------------------------------------
LEG_PART = ("hip", "thigh", "calf")


def _part(name):
    for p in LEG_PART:
        if p in name:
            return p
    raise ValueError(name)


def set_motors(spec, kind, mode, cond, gains=None, prefix="", strength=1.0, k_scale=1.0):
    """Turn the robot's actuators into DC motors.

    mode "pd":     ctrl = joint position target, the motor driver runs the PD loop
                   (Unitree low-level mode), gains = (kp, kd).
    mode "torque": ctrl = joint torque request (feedforward), e.g. from a controller that
                   computes its own PD.
    In both, delivered torque is limited by the current limit and the battery voltage.
    """
    volts = cond.battery_voltage(kind)
    for act in spec.actuators:
        if prefix and not act.name.startswith(prefix):
            continue
        m = MOTORS[kind][_part(act.name)]
        k = m.k * k_scale
        r = m.resistance
        # torque per amp falls about 0.12 %/K as the magnets and windings heat
        thermal = [m.thermal_r, m.thermal_c, 0.0, 0.0012, 25.0, cond.air_temp]
        sat = [m.peak_torque * strength, 0.0, 0.0]
        if mode == "pd":
            kp, kd = gains
            act.set_to_dcmotor(motorconst=[k, k], resistance=r, saturation=sat, thermal=thermal,
                               controller=[kp, 0.0, kd, 0.0, 0.0, volts], ctrlspec=1)
        else:
            act.set_to_dcmotor(motorconst=[k, k], resistance=r, saturation=sat, thermal=thermal,
                               controller=[0.0, 0.0, 0.0, 0.0, 0.0, volts], ctrlspec=4)
        act.ctrllimited = False


def set_joints(spec, kind):
    """Joint damping, dry friction and rotor inertia, and the battery mass, for a robot spec."""
    for j in spec.joints:
        if kind in JOINTS and j.type == mujoco.mjtJoint.mjJNT_HINGE:
            damp, fric, arm = JOINTS[kind][_part(j.name)]
            j.damping = [damp, 0.0, 0.0]
            j.frictionloss, j.armature = fric, arm
    if EXTRA_BASE_MASS[kind]:
        base = spec.worldbody.first_body()
        base.mass += EXTRA_BASE_MASS[kind]


def set_feet(spec, cond, kind):
    """Foot grip and give of the pitch surface (feet have contact priority over the floor).

    The Go2 model's feet (MuJoCo Menagerie) are already soft: a standing Go2 sinks about 13 mm,
    which covers rubber plus surface give. The A2's feet are stiff (about 1.7 mm), so the
    surface's give is added by softening the contact; sink grows about with timeconst^2
    (measured: 1.7, 3.7 and 6.6 mm at 0.02, 0.03 and 0.04 s)."""
    s = SURFACES[cond.surface]
    for g in spec.geoms:
        if g.classname.name == "foot":
            g.friction = [cond.foot_friction, g.friction[1], g.friction[2]]
            if kind == "a2":
                g.solref = [0.02 * float(np.sqrt((A2_SINK + s.sink) / A2_SINK)), 1.0]


A2_SINK = 0.0017   # m, standing A2 foot sink with MuJoCo's default contact (measured)


def add_ground(spec, cond, half=(5.0, 3.5), res=0.05, name="floor"):
    """Ground: a height field over the given area, inside a flat plane, with the surface's
    smooth random bumps, drainage crown (high along y = 0) and divots. Returns the highest point."""
    sf = SURFACES[cond.surface]
    amp = sf.bumps
    mu = cond.foot_friction
    plane = dict(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=[mu, 0.01, 0.005],
                 condim=3)
    if amp <= 0 and sf.crown <= 0 and sf.divots <= 0:
        spec.worldbody.add_geom(name=name, **plane)
        return 0.0
    rng = np.random.default_rng(cond.seed)
    nx, ny = int(2 * half[0] / res) + 1, int(2 * half[1] / res) + 1
    z = rng.normal(0, 1, (ny, nx))
    k = max(int(0.25 / res), 1)                 # Gaussian smoothing, bumps about 0.5 m across
    x = np.arange(-3 * k, 3 * k + 1)
    w = np.exp(-0.5 * (x / k) ** 2)
    w /= w.sum()
    z = np.apply_along_axis(lambda r: np.convolve(r, w, "same"), 1, z)
    z = np.apply_along_axis(lambda c: np.convolve(c, w, "same"), 0, z)
    z = z / (z.std() + 1e-12) * amp
    fx = np.clip(np.minimum(np.arange(nx), nx - 1 - np.arange(nx)) / (3 * k), 0, 1)
    fy = np.clip(np.minimum(np.arange(ny), ny - 1 - np.arange(ny)) / (3 * k), 0, 1)
    z *= np.outer(fy, fx)                       # meet the flat plane at the edges
    xs = np.linspace(-half[0], half[0], nx)
    ys = np.linspace(-half[1], half[1], ny)
    z -= sf.crown * np.abs(ys)[:, None]         # drainage fall to the sides
    nd = rng.poisson(sf.divots * 4 * half[0] * half[1])
    for cx, cy, r, dep in zip(rng.uniform(-half[0], half[0], nd), rng.uniform(-half[1], half[1], nd),
                              rng.uniform(0.03, 0.05, nd), rng.uniform(0.01, 0.03, nd)):
        d2 = (xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2
        z -= dep * np.exp(-d2 / (2 * (r / 1.5) ** 2))
    zmin, zmax = float(z.min()), float(z.max())
    top = max(zmax - zmin, 1e-4)
    hf = spec.add_hfield(name=f"{name}_bumps", size=[half[0], half[1], top, 0.05],
                         nrow=ny, ncol=nx, userdata=((z - zmin) / top).ravel().tolist())
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=hf.name,
                            pos=[0, 0, zmin], friction=[mu, 0.01, 0.005], condim=3)
    outer = dict(plane, pos=[0, 0, zmin - 0.002])     # below the deepest dip
    spec.worldbody.add_geom(name=f"{name}_outer", **outer)
    return zmax


def set_world(spec, cond):
    """Air (density, viscosity, wind) for drag on everything."""
    spec.option.density = cond.air_density
    spec.option.viscosity = cond.air_viscosity
    spec.option.wind = [cond.wind[0], cond.wind[1], 0.0]


def ball_contact(cond):
    """MuJoCo contact parameters for the ball on this surface.

    Rolling: MuJoCo's rolling friction coefficient (a length) gives a resisting torque mu_r N.
    For a hollow-ish ball (I = 2/3 m r^2) rolling without slip, decel = mu_r g / (r (1 + 2/3)).
    Bounce: solref (-stiffness, -damping); damping chosen for the target restitution with a
    mass-spring-damper contact: e = exp(-zeta pi / sqrt(1 - zeta^2)).
    """
    mu_r = cond.rolling_decel * BALL.radius * (1 + 2.0 / 3.0) / G
    e = cond.ball_restitution()
    ln = np.log(e)
    zeta = -ln / np.sqrt(np.pi ** 2 + ln ** 2)
    # contact stiffness scales with gauge pressure; 2e4 N/m per kg at 0.8 bar
    k = 4.0e4 * max(cond.ball_gauge_pressure(), 0.2e5) / BALL.gauge_pressure
    b = 2 * zeta * np.sqrt(k)
    slide = 0.6 * (WET["foot_friction"] if cond.wet else 1.0)
    return dict(friction=[slide, 0.005, mu_r], solref=[-k, -b])


def make_ball_geom(geom, cond):
    """Configure a sphere geom as the match ball (hollow shell, air drag, Magnus lift)."""
    c = ball_contact(cond)
    geom.size = [BALL.radius, 0, 0]
    geom.mass = cond.ball_mass
    geom.condim = 6
    geom.priority = 2
    geom.friction = c["friction"]
    geom.solref = c["solref"]
    geom.typeinertia = mujoco.mjtGeomInertia.mjINERTIA_SHELL
    geom.fluid_ellipsoid = 1.0
    # MuJoCo's blunt drag is C rho A v^2 (no 1/2), so C = Cd / 2. Magnus force is
    # C_M rho V (w x v); C_M = 0.3 matches a lift coefficient of about 0.9 x spin ratio,
    # in line with wind tunnel data for footballs at low spin.
    geom.fluid_coefs = [BALL.drag_coef / 2, 0.0, 0.0, 0.0, 0.3]


def joint_noise(rng, n, scale=1.0):
    return rng.uniform(-1, 1, (n, 12)) * NOISE.joint_pos * scale


# ---------------------------------------------------------------------------
# Battery, energy and motor heat while a match runs (single MjData)
# ---------------------------------------------------------------------------
class PowerTracker:
    """Per robot: electrical power and energy, battery charge and voltage, motor winding
    temperatures and the driver's thermal derating.

    Each physics step: joint current i = tau / K, joint electrical power R i^2 + tau w
    (negative = braking, only regen_eff of it returns to the pack), plus idle draw. Battery
    current I = P / V; terminal voltage V = OCV(soc) - I R_int sets the motors' supply
    voltage (so their top speed). Above max_temp the driver scales torque down linearly to
    zero at cutoff_temp.
    """

    def __init__(self, m, prefix, kind, cond):
        self.kind, self.cond = kind, cond
        self.acts = np.array([i for i in range(m.nu) if m.actuator(i).name.startswith(prefix)])
        self.dofs = m.jnt_dofadr[m.actuator_trnid[self.acts, 0]]
        self.actadr = m.actuator_actadr[self.acts]
        self.K = m.actuator_gainprm[self.acts, 1].copy()
        self.R = m.actuator_gainprm[self.acts, 0].copy()
        self.C = m.actuator_dynprm[self.acts, 3].copy()           # J/K, motor heat capacity
        mot = [MOTORS[kind][_part(m.actuator(i).name)] for i in self.acts]
        self.t_max = np.array([x.max_temp for x in mot])
        self.t_cut = np.array([x.cutoff_temp for x in mot])
        self.bat = BATTERIES[kind]
        self.soc = cond.soc[kind]
        self.current = 0.0
        self.energy_wh = 0.0
        self.peak_power = 0.0
        self.derate = np.ones(len(self.acts))
        self.time = 0.0

    def temps(self, d):
        return self.cond.air_temp + d.act[self.actadr]

    def limit(self, d):
        """Apply thermal derating to the torque requests (torque-mode actuators)."""
        d.ctrl[self.acts] *= self.derate

    def step(self, m, d, dt):
        tau = d.actuator_force[self.acts]
        w = d.qvel[self.dofs]
        i = tau / self.K
        p = self.R * i ** 2 + tau * w
        # heat besides copper loss, into the same motor: joint dry friction and damping
        # (gearbox and bearings) and about 3 % driver loss (EST)
        extra = (m.dof_frictionloss[self.dofs] * np.abs(w) + m.dof_damping[self.dofs] * w ** 2
                 + 0.03 * np.abs(p))
        d.act[self.actadr] += extra * dt / self.C
        p_tot = float(np.sum(np.where(p > 0, p, self.bat.regen_eff * p))) + self.bat.idle_power
        ocv = self.bat.ocv(self.soc, self.cond.air_temp)
        r_int = self.bat.resistance(self.cond.air_temp)
        v = max(ocv - self.current * r_int, 0.5 * ocv)
        self.current = max(p_tot, 0.0) / v
        e_cells = ocv * self.current * dt                     # J drawn from the cells
        self.energy_wh += e_cells / 3600
        self.soc = max(self.soc - e_cells / 3600 / self.bat.capacity_wh, 0.0)
        self.peak_power = max(self.peak_power, p_tot)
        m.actuator_gainprm[self.acts, 7] = v                  # motor supply voltage
        t = self.temps(d)
        self.derate = np.clip((self.t_cut - t) / (self.t_cut - self.t_max), 0.0, 1.0)
        self.time += dt

    def summary(self, d):
        hours = max(self.time, 1e-9) / 3600
        avg = self.energy_wh / hours
        return dict(energy_wh=round(self.energy_wh, 2), avg_power_w=round(avg, 1),
                    peak_power_w=round(self.peak_power, 1), battery=round(self.soc, 4),
                    runtime_min=round(self.bat.capacity_wh / max(avg, 1e-6) * 60, 1),
                    max_motor_temp=round(float(self.temps(d).max()), 1))
