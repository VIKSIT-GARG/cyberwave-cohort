"""Arm control and the pick-and-place skill, identical for the real world and the twin."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .world import ARM, BIN_HALF, BINS, WorldSpec, build_model

HOME = np.array([1.85, -1.72, 1.66, -0.9, 0.0])  # folded away, so the overhead camera sees everything
GRIPS = {"gentle": 0.16, "medium": 0.42, "firm": 0.95, "max": 2.6}  # gripper torque limit, N*m
SPEEDS = {"slow": 0.55, "normal": 1.2, "fast": 2.4}  # peak joint speed while carrying, rad/s
SPOTS = {"centre": (0, 0), "front": (0.031, 0), "back": (-0.031, 0), "left": (0, 0.031), "right": (0, -0.031)}
OPEN = 0.42  # just wider than an item, so the open jaws clear its neighbours
EMPTY = 0.02  # jaw angle below which the fingers met with nothing between them


@dataclass(frozen=True)
class Action:
    """Everything the robot can vary about one pick-and-place."""
    target: str
    bin: str
    grip: str = "gentle"
    speed: str = "fast"
    along_mm: int = 0  # shift of the grasp along the item's long axis
    spot: str = "centre"

    def dict(self):
        return asdict(self)


class GripLost(Exception):
    """Raised by the reflex to stop a motion part-way."""


class Workcell:
    def __init__(self, spec: WorldSpec, recorder=None, reflex=None):
        self.spec = spec
        self.m = build_model(spec)
        self.d = mujoco.MjData(self.m)
        self.scratch = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(j).qposadr[0] for j in ARM]
        self.dadr = [self.m.joint(j).dofadr[0] for j in ARM]
        self.gadr = self.m.joint("gripper").qposadr[0]
        self.act = [self.m.actuator(j).id for j in ARM]
        self.gact = self.m.actuator("gripper").id
        self.site = self.m.site("tcp").id
        self.pads = {self.m.geom("pad_fixed").id, self.m.geom("pad_moving").id}
        self.lim = self.m.jnt_range[[self.m.joint(j).id for j in ARM]]
        self.d.qpos[self.qadr] = HOME if spec.qpos is None else spec.qpos[:5]
        self.d.qpos[self.gadr] = OPEN if spec.qpos is None else spec.qpos[5]
        self.d.ctrl[self.act] = self.d.qpos[self.qadr]
        self.d.ctrl[self.gact] = self.d.qpos[self.gadr]
        self.recorder = recorder
        self.peak = {i.color: 0.0 for i in spec.items}  # peak squeeze, newtons
        self.trace: list[np.ndarray] = []
        self.phase = "idle"
        self.reflex = reflex  # called every 20 ms with the motor-signal history
        self.tripped = None
        self.step(0.15)

    # ---- low level -------------------------------------------------------
    def step(self, seconds: float):
        for _ in range(max(1, int(round(seconds / self.m.opt.timestep)))):
            mujoco.mj_step(self.m, self.d)
            n = int(round(self.d.time / self.m.opt.timestep))
            if n % 5 == 0:
                self._measure()
            if n % 10 == 0:
                self.trace.append(self._signals())
                if self.reflex and self.phase in ("lift", "carry", "lower") and self.reflex(self.trace):
                    self.tripped = {"phase": self.phase, "time": float(self.d.time)}
                    raise GripLost
            if self.recorder:
                self.recorder.tick(self)

    def _measure(self):
        f = np.zeros(6)
        load = {}
        for c in range(self.d.ncon):
            con = self.d.contact[c]
            pad = con.geom1 if con.geom1 in self.pads else con.geom2 if con.geom2 in self.pads else None
            if pad is None:
                continue
            other = con.geom2 if pad == con.geom1 else con.geom1
            name = self.m.geom(other).name
            if name.endswith("_geom"):
                mujoco.mj_contactForce(self.m, self.d, c, f)
                key = (name[:-5], pad)
                load[key] = load.get(key, 0.0) + f[0]
        self.load = load
        for color in self.peak:
            two = [load.get((color, p), 0.0) for p in self.pads]
            # squeeze needs both fingers; one finger alone is only a bump
            self.peak[color] = max(self.peak[color], self._smooth(color, min(two)))

    def _smooth(self, color, v):
        """About 60 ms low-pass, so a brief touch-down spike is not counted as crushing."""
        if not hasattr(self, "_lp"):
            self._lp = {}
        self._lp[color] = 0.85 * self._lp.get(color, 0.0) + 0.15 * v
        return self._lp[color]

    PHASES = ["idle", "approach", "close", "lift", "carry", "lower", "release", "retreat"]

    def _signals(self):
        """What a real SO-101 reports: joint angles, speeds, motor load, and the skill phase."""
        ph = [float(self.phase == p) for p in self.PHASES]
        return np.concatenate([self.d.qpos[self.qadr], [self.d.qpos[self.gadr]], self.d.qvel[self.dadr],
                               self.d.actuator_force[self.act] / 3.35, [self.d.actuator_force[self.gact] / 3.35], ph])

    def solve(self, pos, yaw, q0=None):
        """Joint angles that put the tool at `pos`, pointing down, jaws opening along `yaw`."""
        best = None
        pan = -np.arctan2(pos[1], pos[0] - 0.039)
        seeds = [q0] if q0 is not None else []
        seeds += [np.array([pan, a, b, c, r]) for a, b, c in [(-0.3, 0.6, 1.2), (0.3, 0.2, 1.1), (-0.9, 1.2, 1.2)]
                  for r in (0.0, 1.2, -1.2)]
        for flip in (0, np.pi):
            y = yaw + flip
            x = np.array([np.cos(y), np.sin(y), 0])
            Rt = np.stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]], axis=1)
            for seed in seeds:
                q, err = self._dls(np.asarray(pos), Rt, np.array(seed, float))
                cost = err + (0.002 * abs(q[4]))
                if best is None or cost < best[0]:
                    best = (cost, q, err)
                if err < 1e-3 and abs(q[4]) < 1.7:
                    return q, err
        return best[1], best[2]

    def _dls(self, pos, Rt, q, wr=0.1):
        s, m = self.scratch, self.m
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        err = 1.0
        for _ in range(60):
            s.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, s)
            mujoco.mj_comPos(m, s)
            R = s.site_xmat[self.site].reshape(3, 3)
            ep = pos - s.site_xpos[self.site]
            er = 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
            if np.trace(R.T @ Rt) < 0:
                er = er + 0.3 * R[:, 0]
            err = np.linalg.norm(ep) + 0.05 * np.linalg.norm(er)
            if err < 3e-4:
                break
            mujoco.mj_jacSite(m, s, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], wr * jr[:, self.dadr]])
            e = np.concatenate([ep, wr * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lim[:, 0] + 0.01, self.lim[:, 1] - 0.01)
        return q, err

    def go(self, q, speed):
        q0 = self.d.ctrl[self.act].copy()
        T = max(0.12, 1.5 * np.abs(q - q0).max() / speed)
        n = int(T / 0.02) + 1
        for i in range(1, n + 1):
            u = i / n
            self.d.ctrl[self.act] = q0 + (3 * u**2 - 2 * u**3) * (q - q0)
            self.step(0.02)

    def line(self, p0, p1, yaw, speed, steps=6):
        q = self.d.ctrl[self.act].copy()
        for i in range(1, steps + 1):
            q, _ = self._track(np.asarray(p0) + (np.asarray(p1) - p0) * i / steps, q)
            self.go_raw(q, np.linalg.norm(np.subtract(p1, p0)) / steps / (0.10 * speed))

    def _track(self, pos, q):
        s = self.scratch
        s.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, s)
        return self._dls(pos, self.Rt, q)

    def go_raw(self, q, T):
        q0 = self.d.ctrl[self.act].copy()
        n = max(1, int(T / 0.02))
        for i in range(1, n + 1):
            self.d.ctrl[self.act] = q0 + (q - q0) * i / n
            self.step(0.02)

    def jaw(self, angle, torque, seconds):
        self.m.actuator_forcerange[self.gact] = [-torque, torque]
        q0 = self.d.ctrl[self.gact]
        n = int(seconds / 0.02)
        for i in range(1, n + 1):
            self.d.ctrl[self.gact] = q0 + (angle - q0) * i / n
            self.step(0.02)

    def tcp(self):
        return self.d.site_xpos[self.site].copy()

    # ---- the skill -------------------------------------------------------
    def pick_place(self, act: Action, pose, half, on_phase=None) -> dict:
        """Run the skill. If the reflex fires, open up, back off and go home."""
        self.tripped, self.gap = None, None
        start = len(self.trace)
        try:
            out = self._pick_place(act, pose, half, on_phase)
        except GripLost:
            self.phase = "idle"
            p = self.tcp()
            self.jaw(OPEN, 1.5, 0.2)
            if p[2] < 0.09:
                self.go(self._dls(np.array([p[0], p[1], 0.10]), self._site_R(self.d.ctrl[self.act]),
                                  self.d.ctrl[self.act].copy(), 0.02)[0], 1.5)
            self.go(HOME, 2.6)
            self.step(0.35)
            out = {"reached": True}
        return {**out, "tripped": self.tripped, "closed_on_item": self.gap is not None and self.gap > EMPTY, "trace": np.array(self.trace[start:])}

    def _pick_place(self, act: Action, pose, half, on_phase=None) -> dict:
        """Pick the item believed to be at `pose` = (x, y, yaw, height) and put it in a bin."""
        def phase(name):
            self.phase = name
            if on_phase:
                on_phase(self, name)

        x, y, yaw, z0 = (*pose, 0.0)[:4]
        long = half[0] > half[1] + 1e-4
        along = act.along_mm / 1000 if long else 0.0
        gx, gy = x + along * np.cos(yaw), y + along * np.sin(yaw)
        jaw_yaw = yaw + np.pi / 2 if long else self._nearest_quarter(yaw, gx, gy)
        # keep the fixed finger just clear of the item, whichever way round the wrist ends up
        off = 0.0121 - half[1]
        torque = GRIPS[act.grip]
        phase("approach")
        # inside a bin the jaws open just enough to clear the item, not the walls
        in_bin = any(abs(x - b[0]) < BIN_HALF and abs(y - b[1]) < BIN_HALF for b in BINS.values())
        self.jaw(0.34 if in_bin else OPEN, 1.5, 0.15)
        q_hi, e1 = self._offset_solve((gx, gy, (0.060 if in_bin else 0.075) + z0), jaw_yaw, off, 0.02 if in_bin else 0.1)
        if e1 > 0.004:  # high up, for example on top of an obstacle: come in lower and let the wrist tilt
            turns = (0,) if long else (0, np.pi / 2)
            q_hi, e1 = min((self._offset_solve((gx, gy, h + z0), jaw_yaw + t, off, 0.004)
                            for h in (0.045, 0.033) for t in turns), key=lambda r: r[1])
        if e1 > 0.004:
            phase("idle")
            return {"reached": False}
        self.go(q_hi, 2.6)
        self.Rt = self._site_R(q_hi)
        hi = self._site_p(q_hi)
        lo = np.array([hi[0], hi[1], 0.0160 + 0.003 * in_bin + z0])
        self.line(hi, lo, 0, 1.1)
        self.step(0.08)
        phase("close")
        self.jaw(-0.17, torque, 0.45)
        self.step(0.15)
        self.gap = float(self.d.qpos[self.gadr])  # jaw angle once closed: what the fingers stopped on
        phase("lift")
        v = SPEEDS[act.speed]
        self.line(lo, np.array([hi[0], hi[1], max(0.105, hi[2])]), 0, max(0.5, v))
        phase("carry")
        bx, by = BINS[act.bin]
        sx, sy = SPOTS[act.spot]
        ang = np.arctan2(by, bx - 0.039)
        best = None
        for dy in (np.pi / 2, 0.0, np.pi / 4, -np.pi / 4):
            q, _ = self.solve((bx + sx, by + sy, 0.105), ang + dy)
            # near the wrist limit, being over the right spot matters more than pointing straight down
            q, _ = self._dls(np.array([bx + sx, by + sy, 0.105]), self._site_R(q), q, wr=0.004)
            e = np.linalg.norm(self._site_p(q)[:2] - [bx + sx, by + sy])
            c = e + 0.003 * abs(q[4] - q_hi[4])
            if best is None or c < best[0]:
                best = (c, q, e)
        q_bin = best[1]
        self.go(q_bin, v)
        self.step(0.05)
        phase("lower")
        self.Rt = self._site_R(q_bin)
        a = self._site_p(q_bin)
        self.line(a, np.array([a[0], a[1], 0.052]), 0, max(0.5, v))
        self.step(0.10)
        phase("release")
        self.jaw(0.55, 1.5, 0.25)
        phase("retreat")
        self.line(np.array([a[0], a[1], 0.052]), np.array([a[0], a[1], 0.12]), 0, 1.5)
        self.go(HOME, 2.6)
        self.step(0.35)
        phase("idle")
        return {"reached": True}

    @staticmethod
    def _nearest_quarter(yaw, x, y):
        want = np.arctan2(y, x - 0.039) + np.pi / 2
        return yaw + np.round((want - yaw) / (np.pi / 2)) * np.pi / 2

    def _site_R(self, q):
        self.scratch.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.scratch)
        return self.scratch.site_xmat[self.site].reshape(3, 3).copy()

    def _site_p(self, q):
        self.scratch.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.scratch)
        return self.scratch.site_xpos[self.site].copy()

    def _offset_solve(self, pos, yaw, off, wr):
        q, e = self.solve(pos, yaw)
        ax = self._site_R(q)[:, 0]
        p = np.array(pos) + off * np.array([ax[0], ax[1], 0])
        ya = np.arctan2(ax[1], ax[0])
        x = np.array([np.cos(ya), np.sin(ya), 0])
        Rt = np.stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]], axis=1)
        q, _ = self._dls(p, Rt, q, wr)
        return q, np.linalg.norm(self._site_p(q) - p)

    # ---- ground truth, used only for scoring ------------------------------
    def item_pose(self, color):
        b = self.d.body(color)
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def in_bin(self, color, name) -> bool:
        p, _ = self.item_pose(color)
        bx, by = BINS[name]
        return bool(abs(p[0] - bx) < BIN_HALF and abs(p[1] - by) < BIN_HALF and p[2] < 0.04)

    def crushed(self, color) -> bool:
        return self.peak[color] > self.spec.item(color).crush

    def snapshot(self) -> WorldSpec:
        s = self.spec.clone()
        for it in s.items:
            q = self.d.joint(f"{it.color}_free").qpos
            it.xy, it.z, it.quat = (float(q[0]), float(q[1])), float(q[2]), tuple(q[3:7])
        s.qpos = [*self.d.qpos[self.qadr], self.d.qpos[self.gadr]]
        return s
