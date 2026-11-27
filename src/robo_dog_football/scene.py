"""Builds the match scene: a pitch with walls, two goals, a ball and two robot dogs."""

from pathlib import Path

import mujoco

from . import realism
from .realism import Conditions

ASSETS = Path(__file__).resolve().parent.parent.parent / "assets"

# Pitch size (metres). Goals sit on the short ends at x = +-HALF_LENGTH.
HALF_LENGTH = 4.0
HALF_WIDTH = 2.6
GOAL_HALF_WIDTH = 0.8
GOAL_DEPTH = 0.5
GOAL_HEIGHT = 0.5
WALL_HEIGHT = 0.45
BALL_RADIUS = 0.11

TEAM_COLOURS = {"blue": [0.15, 0.4, 0.95, 1], "red": [0.95, 0.2, 0.15, 1]}


def _robot_spec(kind: str) -> mujoco.MjSpec:
    path = ASSETS / kind / f"{kind}.xml"
    spec = mujoco.MjSpec.from_file(str(path))
    # Make mesh paths absolute so they survive being attached to another spec.
    meshdir = path.parent / (spec.meshdir or "")
    for mesh in spec.meshes:
        mesh.file = str(meshdir / mesh.file)
    spec.meshdir = ""
    spec.option.impratio = 10
    return spec


def prepare_robot(spec: mujoco.MjSpec, kind: str, cond: Conditions, actuation: str = "torque",
                  gains=None, **motor_kw) -> None:
    """Real motors (DC motor model with battery voltage, current limit and winding heat) and
    feet with the friction of the pitch surface."""
    realism.set_motors(spec, kind, "pd" if actuation == "pd" else "torque", cond, gains, **motor_kw)
    realism.set_joints(spec, kind)
    realism.set_feet(spec, cond, kind)


def _add_jersey(body: mujoco.MjsBody, kind: str, colour) -> None:
    """A coloured plate on the robot's back so teams are easy to tell apart."""
    if kind == "go2":
        size, pos = [0.12, 0.05, 0.004], [0.0, 0, 0.062]
    else:
        size, pos = [0.17, 0.09, 0.004], [-0.02, 0, 0.098]
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=colour,
        contype=0, conaffinity=0, group=1, density=0,
    )


def build(home_kind: str = "go2", away_kind: str = "a2", pd_gains=None, timestep=0.001,
          cond: Conditions | None = None) -> mujoco.MjModel:
    """pd_gains: optional {kind: (kp, kd)}. If given, ctrl is a joint position target and the
    motor driver runs the PD loop (as in walking-policy training); otherwise ctrl is a joint
    torque request. Either way the DC motor model limits what the joint actually gets.
    cond: weather, pitch surface and battery charge (realism.Conditions)."""
    cond = cond or Conditions()
    spec = mujoco.MjSpec()
    spec.modelname = "robo_dog_football"
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    realism.set_world(spec, cond)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.stat.center = [0, 0, 0]
    spec.stat.extent = 6

    grass = spec.add_texture(
        name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.16, 0.48, 0.2], rgb2=[0.14, 0.43, 0.18], width=512, height=512,
    )
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.55, 0.7, 0.9], rgb2=[0.15, 0.2, 0.3], width=512, height=3072,
    )
    mat = spec.add_material(name="grass", texrepeat=[8, 8], texuniform=True, reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = grass.name

    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True,
                 diffuse=[0.6, 0.6, 0.6])
    # ground with the bumps and grip of the surface (realism.add_ground)
    zmax = realism.add_ground(spec, cond, half=(HALF_LENGTH + 0.6, HALF_WIDTH + 0.2))
    for g in spec.geoms:
        if g.name.startswith("floor"):
            g.material = "grass"
            g.group = 0

    white = [0.95, 0.95, 0.95, 1]
    line = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=white, contype=0, conaffinity=0, group=1)
    # lines are visual only; make them tall enough to show above the bumps
    L, W, h = HALF_LENGTH, HALF_WIDTH, zmax + 0.0005
    for y in (-W, W):  # touchlines
        wb.add_geom(size=[L, 0.03, h], pos=[0, y, 0], **line)
    for x in (-L, L):  # goal lines
        wb.add_geom(size=[0.03, W, h], pos=[x, 0, 0], **line)
    wb.add_geom(size=[0.03, W, h], pos=[0, 0, 0], **line)  # halfway line
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.7, h], pos=[0, 0, 0],
                rgba=white, contype=0, conaffinity=0, group=1)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.66, h + 0.0005], pos=[0, 0, 0],
                rgba=[0.15, 0.45, 0.19, 1], contype=0, conaffinity=0, group=1)

    board = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0.9, 0.9, 0.92, 1],
                 friction=[0.3, 0.005, 0.001])
    t = 0.05
    for y in (-W - t, W + t):  # side boards
        wb.add_geom(size=[L + 2 * t, t, WALL_HEIGHT / 2], pos=[0, y, WALL_HEIGHT / 2], **board)
    seg = (W - GOAL_HALF_WIDTH) / 2
    for x in (-L - t, L + t):  # end boards either side of the goal mouth
        for s in (-1, 1):
            wb.add_geom(size=[t, seg, WALL_HEIGHT / 2],
                        pos=[x, s * (GOAL_HALF_WIDTH + seg), WALL_HEIGHT / 2], **board)

    # Goals: posts, crossbar and a net box behind the line.
    for side, colour in ((-1, TEAM_COLOURS["blue"]), (1, TEAM_COLOURS["red"])):
        x0 = side * L
        post = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, rgba=[1, 1, 1, 1])
        for s in (-1, 1):
            wb.add_geom(size=[0.03, GOAL_HEIGHT / 2],
                        pos=[x0, s * GOAL_HALF_WIDTH, GOAL_HEIGHT / 2], **post)
        wb.add_geom(size=[0.03, GOAL_HALF_WIDTH], pos=[x0, 0, GOAL_HEIGHT],
                    quat=[0.7071068, 0.7071068, 0, 0], **post)
        net = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=colour[:3] + [0.35],
                   friction=[0.2, 0.005, 0.001])
        xb = x0 + side * GOAL_DEPTH
        wb.add_geom(size=[0.01, GOAL_HALF_WIDTH, GOAL_HEIGHT / 2],
                    pos=[xb, 0, GOAL_HEIGHT / 2], **net)
        for s in (-1, 1):
            wb.add_geom(size=[GOAL_DEPTH / 2, 0.01, GOAL_HEIGHT / 2],
                        pos=[x0 + side * GOAL_DEPTH / 2, s * GOAL_HALF_WIDTH, GOAL_HEIGHT / 2], **net)
        wb.add_geom(size=[GOAL_DEPTH / 2, GOAL_HALF_WIDTH, 0.01],
                    pos=[x0 + side * GOAL_DEPTH / 2, 0, GOAL_HEIGHT], **net)

    # Ball: size 5, hollow shell, air drag and spin lift, bounce and rolling resistance of
    # the pitch surface (see realism.py).
    ball = wb.add_body(name="ball", pos=[0, 0, BALL_RADIUS])
    ball.add_freejoint(name="ball")
    realism.make_ball_geom(ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                         rgba=[1, 1, 1, 1]), cond)
    for k, (axis, rgba) in enumerate((([1, 0, 0], [0.1, 0.1, 0.1, 1]),)):
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS * 0.45, 0, 0],
                      pos=[BALL_RADIUS * 0.62, 0, 0], rgba=rgba, contype=0, conaffinity=0,
                      density=0, group=1)
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS * 0.45, 0, 0],
                      pos=[-BALL_RADIUS * 0.62, 0, 0], rgba=rgba, contype=0, conaffinity=0,
                      density=0, group=1)

    # Robots: home team (blue) attacks +x, away team (red) attacks -x.
    for name, kind, colour, x, yaw_quat in (
        ("home", home_kind, TEAM_COLOURS["blue"], -1.5, [1, 0, 0, 0]),
        ("away", away_kind, TEAM_COLOURS["red"], 1.5, [0, 0, 0, 1]),
    ):
        child = _robot_spec(kind)
        if pd_gains:
            prepare_robot(child, kind, cond, "pd", pd_gains[kind])
        else:
            prepare_robot(child, kind, cond, "torque")
        from .vision import add_cameras
        add_cameras(child, kind)
        root = child.worldbody.first_body()
        root.pos = [0, 0, 0]
        _add_jersey(root, kind, colour)
        frame = wb.add_frame(pos=[x, 0, 0], quat=yaw_quat)
        frame.attach_body(root, f"{name}/", "")

    # Cameras.
    wb.add_camera(name="broadcast", pos=[0, -7.4, 4.6], xyaxes=[1, 0, 0, 0, 0.53, 0.85], fovy=50)
    wb.add_camera(name="top", pos=[0, 0, 11], xyaxes=[1, 0, 0, 0, 1, 0], fovy=50)
    return spec.compile()


if __name__ == "__main__":
    m = build()
    print(m.nbody, m.njnt, m.nu, m.nq)
    for i in range(m.njnt):
        print(i, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i), m.jnt_qposadr[i])
