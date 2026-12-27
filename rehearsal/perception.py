"""Overhead-camera perception. This is the only way the robot learns where things are."""
from __future__ import annotations

import mujoco
import numpy as np
from scipy import ndimage

from .world import BAR, BINS, COLORS, CUBE, OBSTACLE_RGB

OBSTACLE_TOP = 0.045
W, H = 640, 480
CAM, FOVY = np.array([0.17, 0.0, 0.80]), 46.0
F = H / 2 / np.tan(np.radians(FOVY / 2))


class Eyes:
    """One renderer per model, reused across frames."""

    def __init__(self, cell, w=W, h=H):
        self.cell, self.r = cell, mujoco.Renderer(cell.m, h, w)

    def frame(self, camera="top"):
        self.r.update_scene(self.cell.d, camera)
        return self.r.render().copy()

    def close(self):
        self.r.close()


def _to_table(u, v, z):
    s = (CAM[2] - z) / F
    return CAM[0] + (u - W / 2 + 0.5) * s, CAM[1] - (v - H / 2 + 0.5) * s


def _mask(img, rgb):
    x = img.astype(float) + 1
    hue = x / np.linalg.norm(x, axis=2, keepdims=True)
    ref = np.array(rgb) / np.linalg.norm(rgb)
    chroma = x.max(axis=2) - x.min(axis=2)
    return (hue @ ref > 0.965) & (chroma > 60)


def detect(img: np.ndarray) -> dict:
    """{colour: {x, y, yaw, shape, half, where}} plus "obstacle" when one is visible."""
    out = {}
    for name, rgb in [*COLORS.items(), ("obstacle", OBSTACLE_RGB)]:
        lab, n = ndimage.label(_mask(img, rgb))
        if n == 0:
            continue
        sizes = ndimage.sum_labels(np.ones_like(lab), lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < 60:
            continue
        v, u = np.nonzero(lab == k)
        top = OBSTACLE_TOP if name == "obstacle" else 0.025
        x, y = _to_table(u, v, top)
        pts = np.stack([x, y], axis=1)
        yaw, a, b, c = _min_rect(pts)
        shape = "bar" if a > 1.55 * b and a > 0.04 else "cube"
        out[name] = {"x": float(c[0]), "y": float(c[1]), "yaw": float(yaw), "shape": shape,
                     "half": BAR if shape == "bar" else CUBE, "where": where(*c), "z": 0.0}
    o = out.get("obstacle")
    for name, d in out.items():
        if not o or name == "obstacle":
            continue
        k = (CAM[2] - 0.070) / (CAM[2] - 0.025)  # if it sits on top, it is closer to the camera
        x, y = CAM[0] + (d["x"] - CAM[0]) * k, CAM[1] + (d["y"] - CAM[1]) * k
        if np.hypot(x - o["x"], y - o["y"]) < 0.030:
            d["x"], d["y"] = x, y
            d["where"], d["z"] = "on top of the obstacle", OBSTACLE_TOP
    return out


def _min_rect(p):
    best = None
    for t in np.radians(np.arange(0, 90, 1.5)):
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        q = p @ R.T
        lo, hi = q.min(axis=0), q.max(axis=0)
        s = hi - lo
        if best is None or s.prod() < best[0]:
            best = (s.prod(), t, s, R.T @ ((lo + hi) / 2))
    _, t, s, c = best
    return (t, s[0], s[1], c) if s[0] >= s[1] else (t + np.pi / 2, s[1], s[0], c)


def where(x, y):
    for b, (bx, by) in BINS.items():
        if abs(x - bx) < 0.057 and abs(y - by) < 0.057:
            return f"{b} bin"
    return "table"
