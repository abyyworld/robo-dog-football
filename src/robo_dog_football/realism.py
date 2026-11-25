"""Real-world physics for the match: motors, battery, heat, air, pitch surface and ball.

Every number here is taken from a datasheet, paper or measurement where one exists; the
sources are listed in the README ("Realism"). Numbers marked EST are engineering estimates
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


# Ball roll: FIFA turf test, 4 to 10 m from a 1 m ramp (3.2 m/s) gives 0.5 to 1.3 m/s^2;
# natural grass uses the same band but varies more. Bounce: FIFA turf 0.6 to 1.0 m rebound
# from 2 m (e 0.55 to 0.71). Indoor: ball on steel e 0.82 to 0.88 (FIFA ball test) as the
# hard-floor proxy; indoor roll and all foot frictions on these surfaces are EST (Go2 foot
# on tile measured 1.14, rubber on dry concrete 0.6 to 0.85).
SURFACES = {
    "turf": Surface(foot_friction=0.9, ball_rolling_decel=0.8, ball_restitution=0.63),
    "grass": Surface(foot_friction=0.75, ball_rolling_decel=1.0, ball_restitution=0.6),
    "indoor": Surface(foot_friction=1.0, ball_rolling_decel=0.3, ball_restitution=0.8),
}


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
        p_abs = (BALL.gauge_pressure + P_SEA) * (self.air_temp + 273.15) / (inflated_at + 273.15)
        return p_abs - self.pressure

    def ball_restitution(self):
        """Bounce rises with inflation pressure (about +0.1 per bar, EST) and the cover gets
        stiffer and loses more energy in the cold: FIFA's 5 C test allows 125 cm rebound
        against 135 to 155 cm at 20 C at the same pressure, about -0.004 per K."""
        e0 = SURFACES[self.surface].ball_restitution
        dp = (self.ball_gauge_pressure() - BALL.gauge_pressure) / 1e5
        dt = float(np.clip(self.air_temp - 20.0, -25.0, 15.0))
        return float(np.clip(e0 + 0.1 * dp + 0.004 * dt * (dt < 0), 0.3, 0.95))


def random_conditions(rng):
    return Conditions(
        air_temp=float(rng.uniform(0, 35)),
        pressure=float(rng.uniform(0.92, 1.03) * P_SEA),
        wind=tuple(rng.normal(0, 1.5, 2).tolist()),
        surface=str(rng.choice(list(SURFACES))),
        soc={"go2": float(rng.uniform(0.2, 1.0)), "a2": float(rng.uniform(0.2, 1.0))},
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


def foot_friction_scale(kind, cond):
    return SURFACES[cond.surface].foot_friction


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
    s = SURFACES[cond.surface]
    mu_r = s.ball_rolling_decel * BALL.radius * (1 + 2.0 / 3.0) / G
    e = cond.ball_restitution()
    ln = np.log(e)
    zeta = -ln / np.sqrt(np.pi ** 2 + ln ** 2)
    # contact stiffness scales with gauge pressure; 2e4 N/m per kg at 0.8 bar
    k = 4.0e4 * max(cond.ball_gauge_pressure(), 0.2e5) / BALL.gauge_pressure
    b = 2 * zeta * np.sqrt(k)
    return dict(friction=[0.6, 0.005, mu_r], solref=[-k, -b])


def make_ball_geom(geom, cond):
    """Configure a sphere geom as the match ball (hollow shell, air drag, Magnus lift)."""
    c = ball_contact(cond)
    geom.size = [BALL.radius, 0, 0]
    geom.mass = BALL.mass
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
