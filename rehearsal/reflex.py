"""The fast half of the system: a tiny network that feels when the grip is lost.

It sees only what an SO-101's motors report (angles, speeds, load), never a
camera or the simulator's ground truth, and is small enough to run on the CPU
of an edge computer at the full 50 Hz control rate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL = Path(__file__).parent / "assets" / "reflex.onnx"
WINDOW, STRIDE = 16, 2  # 0.32 s of history
GRIP_ANGLE, GRIP_LOAD = 5, 16


def features(trace) -> np.ndarray:
    """Window of motor signals ending at the latest sample."""
    a = np.asarray(trace[-WINDOW:])
    return np.concatenate([a[::STRIDE, 5:17].ravel(), a[-1, 17:], [a[-1, GRIP_ANGLE] - a[0, GRIP_ANGLE]]]).astype(np.float32)


class Reflex:
    def __init__(self, path=MODEL, threshold=0.9, hold=3):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        self.threshold, self.hold, self.count = threshold, hold, 0

    def prob(self, trace) -> float:
        return float(self.s.run(None, {"x": features(trace)[None]})[0][0, 0])

    def __call__(self, trace) -> bool:
        """True once the grip has looked lost for `hold` samples in a row."""
        if len(trace) < WINDOW:
            return False
        self.count = self.count + 1 if self.prob(trace) > self.threshold else 0
        return self.count >= self.hold
