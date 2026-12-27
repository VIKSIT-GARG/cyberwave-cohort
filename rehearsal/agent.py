"""One episode: act, notice, understand, rehearse, correct. Plus the baselines it is compared with."""
from __future__ import annotations

import time

import numpy as np

from .perception import Eyes, detect
from .reflex import Reflex
from .robot import Workcell
from .scenarios import Scenario
from .twin import check_diagnosis, goal_met, rehearse, run_steps, steps, variants
from .vlm import ALONG, CASE, GRIP, SPEED, SPOT, panel
from .world import COLORS

METHODS = ["none", "retry", "vlm", "vlm+rule", "random+twin", "rehearsal"]
PLACE = {"table": "on the table", "on top of the obstacle": "on top of the obstacle"}
GOOD_ENOUGH = 0.8  # below this, the twin looks for better fixes on its own
ASK_BELOW = 0.3  # if even the best fix fails in most rehearsals, ask a person


def seen_goal(seen, s: Scenario) -> bool:
    """The robot's own judgement of success, from the camera alone."""
    w = f"{s.bin} bin"
    return seen.get(s.target, {}).get("where") == w and not any(
        seen.get(c, {}).get("where") == w for c in COLORS if c != s.target)


def describe(s, acts, log, seen, seen_before):
    a = acts[-1]
    did = f"picked at the {a.target} item with grip={a.grip}, speed={a.speed}, along_mm={a.along_mm}, " \
          f"and aimed for the {a.spot} of the {a.bin} bin."
    if log["tripped"]:
        sense = (f"the fingers closed on something solid, but the motors felt the grip fail during the "
                 f"{log['tripped']['phase']} phase, so the robot stopped and went home." if log["closed_on_item"] else
                 "the fingers closed all the way with nothing between them, so the robot stopped and went home.")
    elif not log["reached"]:
        sense = "the arm could not reach the item."
    else:
        sense = "the motors felt a normal grip and the arm finished its motion."
    loc = [f"{c} {d['shape']} is {PLACE.get(d['where'], 'in the ' + d['where'])}"
           for c, d in seen.items() if c != "obstacle"]
    b, n = seen_before.get(a.target), seen.get(a.target)
    mm = 0 if not b or not n else 1000 * np.hypot(b["x"] - n["x"], b["y"] - n["y"])
    shift = f" The {a.target} item is now {mm:.0f} mm from where the robot reached for it." if mm else ""
    return did, sense + " The camera check now says: " + ", ".join(loc) + "." + shift + \
        (" There is a magenta obstacle in a bin." if "obstacle" in seen else "") + " The task is not complete."


def random_fixes(rng, seen, s, n=4):
    wrong = [c for c in COLORS if c != s.target and seen.get(c, {}).get("where") == f"{s.bin} bin"]
    out = []
    while len(out) < n:
        f = {"grip": str(rng.choice(GRIP)), "speed": str(rng.choice(SPEED)), "along_mm": int(rng.choice(ALONG)),
             "spot": str(rng.choice(SPOT)), "remove_first": str(rng.choice(["none", *wrong]))}
        if f not in out:
            out.append(f)
    return out


def bump(cell, s: Scenario):
    if s.nudge:
        q = cell.d.joint(f"{s.target}_free").qpos
        q[0] += s.nudge[0]
        q[1] += s.nudge[1]


def run(s: Scenario, method: str, vlm=None, max_fixes=2, hooks=None, k=6, check=True) -> dict:
    """Run one scenario with one method. Scoring uses ground truth; decisions never do."""
    rng = np.random.default_rng([s.seed, 31])
    h = hooks or {}
    cell = Workcell(s.spec, recorder=h.get("recorder"), reflex=Reflex())
    eyes = Eyes(cell)
    look = lambda: detect(eyes.frame())  # noqa: E731
    img_before = eyes.frame()
    seen_before = detect(img_before)
    acts = [s.first_action()]
    bump(cell, s)
    log = run_steps(cell, seen_before, acts)[-1]
    img_now, seen = eyes.frame(), look()
    rec = {"seed": s.seed, "cause": s.cause, "method": method, "instruction": s.instruction(),
           "first_ok": seen_goal(seen, s), "rounds": [], "asked_human": False}
    tried: list[str] = []
    while not seen_goal(seen, s) and method != "none" and len(rec["rounds"]) < max_fixes:
        t0, rnd = time.time(), {}
        if s.target not in seen:
            rec["asked_human"] = True
            break
        if method == "retry":
            a = acts[-1]
            fix = {"grip": a.grip, "speed": a.speed, "along_mm": a.along_mm, "spot": a.spot, "remove_first": "none"}
        else:
            if method == "random+twin":
                fixes, cause = random_fixes(rng, seen, s), None
            else:
                did, sense = describe(s, acts, log, seen, seen_before)
                past = f"FIXES ALREADY TRIED WITHOUT SUCCESS: {'; '.join(tried)}\n" if tried else ""
                prompt = CASE.format(instruction=s.instruction(), did=did, sensors=sense, history=past)
                ans = vlm.ask(prompt, panel(img_before, img_now, eyes.frame("front")))
                fixes, cause = ans["fixes"], ans["cause"]
                rnd["vlm"] = ans
            if method == "vlm":
                fix = fixes[0]
            elif method == "vlm+rule":  # the same clean-up rule the twin's own variations use
                wrong = [c for c in COLORS if c != s.target and seen.get(c, {}).get("where") == f"{s.bin} bin"]
                fix = {**fixes[0], "remove_first": wrong[0] if wrong else "none"}
            else:
                t1 = time.time()
                last = acts[-1]
                observed = {"phase": log["tripped"]["phase"] if log["tripped"] else None,
                            "closed_on_item": log["closed_on_item"]}
                widened, support = cause is None, None
                if cause is None:  # no diagnosis: consider every hidden cause equally
                    from .twin import PHYSICAL, guess
                    shp = seen[s.target]["shape"]
                    beliefs = [guess(PHYSICAL[i % 3], shp, rng) for i in range(k)]
                elif check and last.target == s.target and last.target in seen_before:
                    beliefs, support, widened = check_diagnosis(cause, seen_before, last, observed, Reflex, rng)
                else:
                    from .twin import guess
                    beliefs = [guess(cause, seen[s.target]["shape"], rng) for _ in range(k)]
                if "on_rehearsal" in h:
                    h["on_rehearsal"](cell, rnd, fixes, beliefs, seen)
                table = rehearse(fixes, beliefs, seen, s.target, s.bin, rng, k, h.get("on_rollout"))
                if max(r["wins"] for r in table) / k < GOOD_ENOUGH:  # none convincing: let the twin explore
                    more = variants(table, seen, s.target, s.bin, rng)
                    table += [{**r, "from_twin": True} for r in
                              rehearse(more, beliefs, seen, s.target, s.bin, rng, k, h.get("on_rollout"))]
                best = max(table, key=lambda r: r["wins"])  # ties go to the earlier suggestion
                rnd |= {"support": support, "widened": widened, "table": table,
                        "rehearsal_seconds": round(time.time() - t1, 2)}
                if best["wins"] / best["tries"] < ASK_BELOW:
                    rec["asked_human"] = True
                    rec["rounds"].append(rnd)
                    break
                fix = best["fix"]
        rnd |= {"fix": fix, "think_seconds": round(time.time() - t0, 2)}
        if "on_fix" in h:
            h["on_fix"](cell, rnd)
        tried.append(", ".join(f"{a}={b}" for a, b in fix.items()))
        acts = steps(fix, s.target, s.bin)
        img_before, seen_before = img_now, seen
        log = run_steps(cell, seen, acts)[-1]
        img_now, seen = eyes.frame(), look()
        rnd["seen_ok"] = seen_goal(seen, s)
        rec["rounds"].append(rnd)
    rec["believes_done"] = seen_goal(seen, s)
    rec["success"] = goal_met(cell, s.target, s.bin)
    rec["damaged"] = cell.crushed(s.target)
    eyes.close()
    return rec
