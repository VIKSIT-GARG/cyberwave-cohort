"""Seeded situations. Each one hides something from the robot."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import Action
from .world import COLORS, Item, WorldSpec

CAUSES = ["slippery", "unbalanced", "moved", "blocked", "wrong_item"]


@dataclass
class Scenario:
    seed: int
    cause: str | None
    spec: WorldSpec
    target: str
    bin: str
    nudge: tuple[float, float] | None = None  # someone bumps the item after the robot looked
    confused_with: str | None = None  # the robot misreads which item it was asked for

    def first_action(self) -> Action:
        return Action(self.confused_with or self.target, self.bin, "medium", "fast")

    def instruction(self):
        return f"Put the {self.target} item in the {self.bin} bin."


def sample(seed: int, cause: str | None) -> Scenario:
    r = np.random.default_rng([seed, 7919, 0 if cause is None else CAUSES.index(cause) + 1])
    lanes = r.permutation([-0.085, 0.0, 0.085])
    colors = list(r.permutation(list(COLORS)))
    items = []
    for c, y in zip(colors, lanes):
        shape = "bar" if r.random() < 0.5 else "cube"
        items.append(Item(c, shape, (r.uniform(0.195, 0.245), y + r.uniform(-0.008, 0.008)),
                          r.uniform(-0.5, 0.5) + (np.pi / 2 if r.random() < 0.3 else 0),
                          mass=r.uniform(0.035, 0.06), mu=r.uniform(0.55, 0.8), crush=r.uniform(25, 60)))
    t = items[0]
    bin_ = "left" if r.random() < 0.5 else "right"
    s = Scenario(seed, cause, WorldSpec(items), t.color, bin_)
    if cause == "slippery":
        t.mu = r.uniform(0.18, 0.30)
    elif cause == "unbalanced":
        t.shape, t.mass, t.mu = "bar", r.uniform(0.08, 0.11), r.uniform(0.35, 0.5)
        t.com = r.choice([-1, 1]) * r.uniform(0.014, 0.022)
    elif cause == "moved":
        a = r.uniform(0, 2 * np.pi)
        d = r.uniform(0.022, 0.034)
        s.nudge = (float(d * np.cos(a)), float(d * np.sin(a)))
    elif cause == "blocked":
        d, side = r.uniform(0.010, 0.018), int(r.integers(4)) * np.pi / 2  # off to one side, so a gap is left
        s.spec.obstacle = (bin_, float(d * np.cos(side)), float(d * np.sin(side)))
    elif cause == "wrong_item":
        s.confused_with = items[int(r.integers(1, 3))].color
    return s
