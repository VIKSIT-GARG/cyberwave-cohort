"""Collect motor traces in simulation, train the reflex, export it to ONNX, report held-out results."""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from rehearsal.reflex import MODEL, WINDOW, Reflex, features  # noqa: E402
from rehearsal.robot import GRIPS, SPEEDS, Action, Workcell  # noqa: E402
from rehearsal.scenarios import CAUSES, sample  # noqa: E402

BASE = 1_000_000  # training seeds never overlap the benchmark's


def rollout(seed):
    r = np.random.default_rng(seed)
    cause = [None, "slippery", "unbalanced", "moved"][seed % 4]
    s = sample(seed, cause)
    w = Workcell(s.spec)
    it = s.spec.item(s.target)
    held = []
    orig = w._signals

    def spy():
        held.append(np.linalg.norm(w.item_pose(s.target)[0] - w.tcp()) < 0.035)
        return orig()
    w._signals = spy
    held += [False] * len(w.trace)
    if s.nudge:
        q = w.d.joint(f"{s.target}_free").qpos
        q[0] += s.nudge[0]; q[1] += s.nudge[1]
    act = Action(s.target, s.bin, r.choice(list(GRIPS)[1:]), r.choice(list(SPEEDS)), 0)
    w.pick_place(act, (*it.xy, it.yaw), it.half)
    X, y = [], []
    for i in range(WINDOW, len(w.trace)):
        if w.trace[i][17 + 3] or w.trace[i][17 + 4] or w.trace[i][17 + 5]:  # lift, carry, lower
            X.append(features(w.trace[: i + 1][-WINDOW:])); y.append(not held[i])
    return np.array(X, np.float32), np.array(y), seed


def export(clf, mu, sd):
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
    inits = [nh.from_array(mu.astype(np.float32), "mu"), nh.from_array(sd.astype(np.float32), "sd")]
    nodes = [h.make_node("Sub", ["x", "mu"], ["a"]), h.make_node("Div", ["a", "sd"], ["h0"])]
    n = len(clf.coefs_)
    for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        inits += [nh.from_array(W.astype(np.float32), f"W{i}"), nh.from_array(b.astype(np.float32), f"b{i}")]
        nodes.append(h.make_node("Gemm", [f"h{i}", f"W{i}", f"b{i}"], [f"z{i}"]))
        nodes.append(h.make_node("Relu" if i < n - 1 else "Sigmoid", [f"z{i}"], [f"h{i+1}" if i < n - 1 else "p"]))
    g = h.make_graph(nodes, "reflex", [h.make_tensor_value_info("x", T.FLOAT, [None, len(mu)])],
                     [h.make_tensor_value_info("p", T.FLOAT, [None, 1])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(MODEL))


if __name__ == "__main__":
    from sklearn.neural_network import MLPClassifier
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    with Pool(4) as p:
        R = p.map(rollout, range(BASE, BASE + n), chunksize=4)
    cut = int(n * 0.75)
    Xa, ya = np.concatenate([r[0] for r in R[:cut]]), np.concatenate([r[1] for r in R[:cut]])
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-3
    clf = MLPClassifier((48, 24), alpha=1e-3, max_iter=60, early_stopping=True, random_state=0).fit((Xa - mu) / sd, ya)
    export(clf, mu, sd)
    rx = Reflex()
    lost = caught = kept = false = 0
    for X, y, _ in R[cut:]:  # whole episodes the network never saw
        p_ = rx.s.run(None, {"x": X})[0][:, 0] > rx.threshold
        run = np.convolve(p_, np.ones(rx.hold), "full")[: len(p_)] >= rx.hold
        if y.any():
            lost += 1; caught += bool(run.any())
        else:
            kept += 1; false += bool(run.any())
    dummy = [np.zeros(25)] * WINDOW
    t = time.perf_counter()
    for _ in range(2000):
        rx.prob(dummy)
    us = (time.perf_counter() - t) / 2000 * 1e6
    out = {"train_episodes": cut, "test_episodes": n - cut, "grips_lost": lost, "caught": caught, "grips_kept": kept,
           "false_alarms": false, "latency_us_this_cpu": round(us, 1), "size_kb": round(MODEL.stat().st_size / 1024, 1)}
    Path(__file__).parents[1].joinpath("docs/reflex.json").write_text(json.dumps(out, indent=1))
    print(out)
