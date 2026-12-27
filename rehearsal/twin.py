"""The digital twin: rebuild the scene from what was seen, check the diagnosis, practise fixes.

Nothing in this file may touch the real world's hidden values. The twin's inputs
are camera detections, the diagnosis, and broad guesses about each cause.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .perception import where
from .robot import Action, Workcell
from .world import BINS, COLORS, Item, WorldSpec

PHYSICAL = ["slippery", "unbalanced", "moved"]


@dataclass
class Belief:
    """One guess at the hidden physics of the target item."""
    cause: str
    mu: float
    mass: float
    com: float
    crush: float
    nudge: tuple[float, float] = (0.0, 0.0)


def guess(cause, shape, rng) -> Belief:
    b = Belief(cause, rng.uniform(0.5, 0.8), rng.uniform(0.03, 0.07), 0.0, rng.uniform(25, 60))
    if cause == "slippery":
        b.mu = rng.uniform(0.12, 0.38)
    elif cause == "unbalanced":
        b.mu, b.mass = rng.uniform(0.3, 0.65), rng.uniform(0.07, 0.13)
        b.com = float(rng.choice([-1, 1]) * rng.uniform(0.008, 0.026)) if shape == "bar" else 0.0
    elif cause == "moved":
        a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0.015, 0.045)
        b.nudge = (d * np.cos(a), d * np.sin(a))
    return b


def twin_spec(seen: dict, target: str, b: Belief, rng) -> WorldSpec:
    items = []
    for c in COLORS:
        if c not in seen:
            continue
        d = seen[c]
        in_bin = where(d["x"], d["y"]) != "table"
        it = Item(c, d["shape"], (d["x"] + rng.normal(0, 0.0012), d["y"] + rng.normal(0, 0.0012)),
                  d["yaw"] + rng.normal(0, 0.025), z=d["half"][2] + d["z"] + (0.003 if in_bin else 0.0005))
        if c == target:
            it.mu, it.mass, it.com, it.crush = b.mu, b.mass, b.com, b.crush
        else:
            it.mu, it.mass, it.crush = rng.uniform(0.5, 0.8), rng.uniform(0.03, 0.07), rng.uniform(25, 60)
        items.append(it)
    obs = None
    if "obstacle" in seen:
        o = seen["obstacle"]
        k = min(BINS, key=lambda n: np.hypot(o["x"] - BINS[n][0], o["y"] - BINS[n][1]))
        obs = (k, o["x"] - BINS[k][0], o["y"] - BINS[k][1])
    return WorldSpec(items, obs)


def steps(fix: dict, target: str, bin_: str) -> list[Action]:
    """Turn a fix into skill calls. A wrong item goes to the other bin first."""
    out = []
    if fix["remove_first"] not in ("none", target):
        out.append(Action(fix["remove_first"], "left" if bin_ == "right" else "right", "medium", "normal"))
    out.append(Action(target, bin_, fix["grip"], fix["speed"], fix["along_mm"], fix["spot"]))
    return out


def run_steps(cell: Workcell, seen: dict, acts: list[Action], on_phase=None) -> list[dict]:
    logs = []
    for a in acts:
        d = seen.get(a.target)
        if d is None:
            logs.append({"reached": False, "tripped": None, "closed_on_item": False})
            continue
        logs.append(cell.pick_place(a, (d["x"], d["y"], d["yaw"], d["z"]), d["half"], on_phase))
    return logs


def goal_met(cell: Workcell, target, bin_) -> bool:
    return (cell.in_bin(target, bin_) and not cell.crushed(target)
            and not any(cell.in_bin(i.color, bin_) for i in cell.spec.items if i.color != target))


def reproduces(b: Belief, seen_before, act: Action, observed: dict, reflex_cls, rng) -> bool:
    """Would the failed attempt have failed the same way if this belief were true?"""
    cell = Workcell(twin_spec(seen_before, act.target, b, rng), reflex=reflex_cls())
    q = cell.d.joint(f"{act.target}_free").qpos
    q[0] += b.nudge[0]
    q[1] += b.nudge[1]
    log = run_steps(cell, seen_before, [act])[0]
    phase = log["tripped"]["phase"] if log["tripped"] else None
    if log["closed_on_item"] != observed["closed_on_item"]:
        return False
    if observed["phase"] is None:
        return phase is None and not cell.in_bin(act.target, act.bin)
    return phase == observed["phase"]


def check_diagnosis(cause, seen_before, act, observed, reflex_cls, rng, n=12):
    """Keep the guesses that reproduce the failure. If too few do, widen the search.

    Returns (beliefs, support, widened): support is the share of guesses under the
    stated cause that made the twin fail the way the robot did.
    """
    shape = seen_before[act.target]["shape"]
    if cause not in PHYSICAL:  # a blocked bin or a wrong item is visible, not hidden physics
        return [guess(cause, shape, rng) for _ in range(6)], None, False
    draws = [guess(cause, shape, rng) for _ in range(n)]
    keep = [b for b in draws if reproduces(b, seen_before, act, observed, reflex_cls, rng)]
    support = len(keep) / n
    if support >= 0.2:
        return keep, support, False
    pool = [guess(c, shape, rng) for c in PHYSICAL for _ in range(n // 2)]
    keep += [b for b in pool if reproduces(b, seen_before, act, observed, reflex_cls, rng)]
    return keep or draws, support, True


def variants(table, seen, target, bin_, rng, n=4) -> list[dict]:
    """More fixes to practise when none of the first ones worked: change the best one a little."""
    tried = [r["fix"] for r in table]
    wrong = next((c for c in COLORS if c != target and seen.get(c, {}).get("where") == f"{bin_} bin"), "none")
    options = {"grip": ["medium", "firm", "max"], "speed": ["slow", "normal", "fast"],
               "along_mm": [-16, 0, 16] if seen[target]["shape"] == "bar" else [0],
               "spot": ["centre", "front", "back", "left", "right"] if "obstacle" in seen else ["centre"]}
    base = max(table, key=lambda r: r["wins"])["fix"]
    out = []
    for _ in range(200):
        f = {**base, "remove_first": wrong}
        for key in rng.choice(list(options), 2, replace=False):
            f[key] = options[key][int(rng.integers(len(options[key])))]
        if f not in tried and f not in out:
            out.append(f)
        if len(out) == n:
            break
    return out


def rehearse(fixes, beliefs, seen_now, target, bin_, rng, k=6, on_rollout=None) -> list[dict]:
    """Try every fix in the same k imagined worlds. Returns each fix with its success rate."""
    seeds = rng.integers(0, 2**31, k)
    picks = [beliefs[i % len(beliefs)] for i in rng.permutation(max(k, len(beliefs)))[:k]]
    out = []
    for fi, fix in enumerate(fixes):
        wins = []
        for ki in range(k):
            r = np.random.default_rng(seeds[ki])
            cell = Workcell(twin_spec(seen_now, target, picks[ki], r))
            if on_rollout:
                on_rollout(cell, fi, ki)
            run_steps(cell, seen_now, steps(fix, target, bin_))
            wins.append(goal_met(cell, target, bin_))
        out.append({"fix": fix, "wins": int(sum(wins)), "tries": k})
    return out
