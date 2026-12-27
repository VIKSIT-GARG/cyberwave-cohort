"""The simulated workcell: an SO-101, three items, two bins.

One `WorldSpec` describes everything physical. The "real" world is built from a
spec whose friction, balance point and crush limit the robot never sees. The
digital twin is built from a spec filled in from camera perception and priors.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).parent / "assets" / "so101"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
COLORS = {"red": (0.85, 0.10, 0.10), "green": (0.10, 0.65, 0.20), "blue": (0.12, 0.25, 0.85)}
OBSTACLE_RGB = (0.80, 0.15, 0.80)
BINS = {"left": (0.125, 0.200), "right": (0.125, -0.200)}
BIN_HALF, BIN_H, WALL = 0.055, 0.035, 0.002
CUBE = (0.013, 0.013, 0.013)
BAR = (0.032, 0.011, 0.012)  # long axis is local x


@dataclass
class Item:
    color: str
    shape: str  # "cube" or "bar"
    xy: tuple[float, float]
    yaw: float = 0.0
    z: float | None = None
    quat: tuple | None = None
    mass: float = 0.04
    mu: float = 0.7
    com: float = 0.0  # balance point offset along the long axis, metres
    crush: float = 22.0  # newtons of squeeze before the item is damaged

    @property
    def half(self):
        return CUBE if self.shape == "cube" else BAR


@dataclass
class WorldSpec:
    items: list[Item]
    obstacle: tuple[str, float, float] | None = None  # bin, dx, dy
    qpos: list[float] | None = None
    extra: dict = field(default_factory=dict)

    def clone(self) -> "WorldSpec":
        return copy.deepcopy(self)

    def item(self, color: str) -> Item:
        return next(i for i in self.items if i.color == color)


def _pad(body, name, pos, tilt):
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.003, 0.007, 0.018], pos=pos,
                  quat=[np.cos(tilt / 2), 0, np.sin(tilt / 2), 0], rgba=[0.15, 0.15, 0.15, 1], group=4,
                  contype=1, conaffinity=1, condim=4, friction=[0.7, 0.006, 0.0001],
                  solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2], mass=0.002)


@lru_cache(maxsize=1)
def _jaw_transform():
    """Pose of the gripper frame inside the moving-jaw frame when the jaw angle is 0."""
    m = mujoco.MjModel.from_xml_path(str(ASSETS / "so101_new_calib.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g, j = m.body("gripper").id, m.body("moving_jaw_so101_v1").id
    Rg, Rj = d.xmat[g].reshape(3, 3), d.xmat[j].reshape(3, 3)
    return Rj.T @ Rg, Rj.T @ (d.xpos[g] - d.xpos[j])


def build_model(spec: WorldSpec) -> mujoco.MjModel:
    s = mujoco.MjSpec.from_file(str(ASSETS / "so101_new_calib.xml"))
    s.option.timestep = 0.002
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.visual.headlight.ambient = [0.35] * 3
    s.visual.headlight.diffuse = [0.45] * 3
    s.visual.headlight.specular = [0, 0, 0]
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
    s.visual.quality.offsamples = 2
    s.visual.quality.shadowsize = 1024
    for g in s.geoms:  # contact happens at the finger pads only
        g.contype = g.conaffinity = 0

    grip = s.body("gripper")
    _pad(grip, "pad_fixed", [-0.0126, 0, -0.088], 0.12)
    R, p = _jaw_transform()
    local = np.array([0.0126, 0, -0.088])
    q = np.zeros(4)
    c, sn = np.cos(-0.12), np.sin(-0.12)
    tilt = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    mujoco.mju_mat2Quat(q, (R @ tilt).flatten())
    _pad(s.body("moving_jaw_so101_v1"), "pad_moving", (R @ local + p).tolist(), 0.0)
    s.geom("pad_moving").quat = q
    grip.add_site(name="tcp", pos=[0.006, 0, -0.094], size=[0.002] * 3, group=5)

    # The jaw servo closes briskly even when its torque limit is set low.
    s.joint("gripper").damping = [0.05, 0, 0]
    s.joint("gripper").armature = 0.004
    ga = s.actuator("gripper")
    ga.gainprm[0], ga.biasprm[1], ga.biasprm[2] = 60, -60, -0.6

    w = s.worldbody
    w.add_light(pos=[0.3, -0.4, 1.2], dir=[-0.15, 0.35, -1], diffuse=[0.55] * 3, castshadow=True)
    w.add_light(pos=[0.1, 0.5, 1.2], dir=[0.1, -0.4, -1], diffuse=[0.25] * 3, castshadow=False)
    solid = dict(contype=1, conaffinity=1, condim=4, friction=[0.6, 0.005, 0.0001])
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.32, 0.36, 0.02], pos=[0.14, 0, -0.02],
               rgba=[0.86, 0.87, 0.88, 1], **solid)
    w.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.5],
               rgba=[0.30, 0.33, 0.37, 1], **solid)
    for name, (bx, by) in BINS.items():
        rgba = [0.55, 0.58, 0.62, 1]
        w.add_geom(name=f"bin_{name}_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BIN_HALF, BIN_HALF, 0.001],
                   pos=[bx, by, 0.001], rgba=[0.42, 0.45, 0.50, 1], **solid)
        for i, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
            size = [WALL, BIN_HALF + WALL, BIN_H / 2] if dx else [BIN_HALF + WALL, WALL, BIN_H / 2]
            w.add_geom(name=f"bin_{name}_wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size,
                       pos=[bx + dx * BIN_HALF, by + dy * BIN_HALF, BIN_H / 2], rgba=rgba, **solid)
    if spec.obstacle:
        b, dx, dy = spec.obstacle
        w.add_geom(name="obstacle", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.021, 0.0215, 0],
                   pos=[BINS[b][0] + dx, BINS[b][1] + dy, 0.0235], rgba=[*OBSTACLE_RGB, 1], **solid)

    for it in spec.items:
        hx, hy, hz = it.half
        z = it.z if it.z is not None else hz + 0.0005
        quat = it.quat if it.quat is not None else (np.cos(it.yaw / 2), 0, 0, np.sin(it.yaw / 2))
        b = w.add_body(name=it.color, pos=[*it.xy, z], quat=quat)
        b.add_freejoint(name=f"{it.color}_free")
        b.explicitinertial = True
        b.mass = it.mass
        b.ipos = [it.com, 0, 0]
        b.inertia = [it.mass / 3 * (hy**2 + hz**2), it.mass / 3 * (hx**2 + hz**2), it.mass / 3 * (hx**2 + hy**2)]
        b.add_geom(name=f"{it.color}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz],
                   rgba=[*COLORS[it.color], 1], contype=1, conaffinity=1, condim=4, priority=1,
                   friction=[it.mu, 0.006 * it.mu / 0.7, 0.0001], solref=[0.004, 1],
                   solimp=[0.95, 0.99, 0.001, 0.5, 2])

    # top: straight down, image up = +y. front: what a person standing opposite sees.
    w.add_camera(name="top", pos=[0.17, 0, 0.80], quat=[1, 0, 0, 0], fovy=46)
    eye, at = np.array([0.62, -0.30, 0.42]), np.array([0.13, 0.0, 0.05])
    f = (at - eye) / np.linalg.norm(at - eye)
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
    qf = np.zeros(4)
    mujoco.mju_mat2Quat(qf, np.stack([r, np.cross(r, f), -f], axis=1).flatten())
    w.add_camera(name="front", pos=eye.tolist(), quat=qf, fovy=48)
    return s.compile()
