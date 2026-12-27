import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import pytest

from rehearsal.agent import run, seen_goal
from rehearsal.perception import Eyes, detect
from rehearsal.reflex import Reflex
from rehearsal.robot import Action, Workcell
from rehearsal.scenarios import CAUSES, sample
from rehearsal.twin import Belief, reproduces, steps, twin_spec
from rehearsal.vlm import VLM, parse
from rehearsal.world import Item, WorldSpec

GOOD = {"grip": "firm", "speed": "fast", "along_mm": 0, "spot": "centre", "remove_first": "none"}


def test_camera_finds_items_within_3_mm():
    s = sample(11, None)
    e = Eyes(Workcell(s.spec))
    seen = detect(e.frame())
    e.close()
    for it in s.spec.items:
        assert np.hypot(seen[it.color]["x"] - it.xy[0], seen[it.color]["y"] - it.xy[1]) < 0.003
        assert seen[it.color]["shape"] == it.shape


@pytest.mark.parametrize("bin_", ["left", "right"])
def test_ordinary_item_reaches_its_bin(bin_):
    it = Item("red", "cube", (0.22, 0.0))
    c = Workcell(WorldSpec([it]), reflex=Reflex())
    out = c.pick_place(Action("red", bin_, "medium", "normal"), (0.22, 0.0, 0.0), it.half)
    assert c.in_bin("red", bin_) and out["closed_on_item"] and out["tripped"] is None


def test_reflex_fires_when_the_fingers_close_on_nothing():
    it = Item("red", "cube", (0.22, 0.05))
    c = Workcell(WorldSpec([it]), reflex=Reflex())
    out = c.pick_place(Action("red", "left", "medium", "normal"), (0.22, -0.02, 0.0), it.half)
    assert out["tripped"] and not out["closed_on_item"]


def test_twin_never_copies_hidden_physics():
    s = sample(3, "slippery")
    e = Eyes(Workcell(s.spec))
    seen = detect(e.frame())
    e.close()
    b = Belief("slippery", 0.21, 0.05, 0.0, 40.0)
    t = twin_spec(seen, s.target, b, np.random.default_rng(0)).item(s.target)
    assert (t.mu, t.mass, t.crush) == (0.21, 0.05, 40.0)


def test_twin_rejects_an_explanation_that_does_not_match_the_motors():
    s = sample(3, None)
    e = Eyes(Workcell(s.spec))
    seen = detect(e.frame())
    e.close()
    ordinary = Belief("slippery", 0.75, 0.04, 0.0, 40.0)
    act = Action(s.target, s.bin, "medium", "normal")
    assert not reproduces(ordinary, seen, act, {"phase": "lift", "closed_on_item": True}, Reflex, np.random.default_rng(0))


def test_wrong_item_is_moved_to_the_other_bin_first():
    a = steps({**GOOD, "remove_first": "red"}, "green", "left")
    assert [(x.target, x.bin) for x in a] == [("red", "right"), ("green", "left")]
    assert len(steps({**GOOD, "remove_first": "green"}, "green", "left")) == 1


def test_goal_needs_the_right_item_and_nothing_else():
    s = sample(3, "wrong_item")
    s.target, s.bin = "green", "left"
    here, table = {"where": "left bin"}, {"where": "table"}
    assert seen_goal({"green": here, "red": table}, s)
    assert not seen_goal({"green": here, "red": here}, s)
    assert not seen_goal({}, s)


def test_model_answers_are_checked():
    ok = parse("Sure! " + json.dumps({"seen": "x", "cause": "moved", "fixes": [GOOD, GOOD, {**GOOD, "along_mm": 12}]}))
    assert [f["along_mm"] for f in ok["fixes"]] == [0, 16]
    for bad in ["no json", '{"cause": "gremlins", "fixes": []}', '{"cause": "moved", "fixes": [{"grip": "crush"}]}']:
        with pytest.raises(ValueError):
            parse(bad)


def test_hosted_reply_is_found_wherever_the_provider_puts_it(tmp_path, monkeypatch):
    v = VLM("cyberwave", tmp_path)
    v.uuid = "u"
    ans = json.dumps({"seen": "s", "cause": "blocked", "fixes": [GOOD]})
    monkeypatch.setattr("rehearsal.vlm._post", lambda *a, **k: {"output": {"text": f"```json\n{ans}\n```"}, "model": "m"})
    from PIL import Image
    assert v.ask("p", Image.new("RGB", (8, 8)))["cause"] == "blocked"


@pytest.mark.parametrize("cause", CAUSES)
def test_same_seed_gives_the_same_episode(cause):
    a, b = (run(sample(7, cause), "retry") for _ in range(2))
    assert json.dumps(a["rounds"][-1:] and a["rounds"][-1]["fix"]) == json.dumps(b["rounds"][-1:] and b["rounds"][-1]["fix"])
    assert a["success"] == b["success"]
