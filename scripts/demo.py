"""Run one failure from start to finish and print what the robot is thinking.

  python scripts/demo.py slippery                       everything on this computer
  python scripts/demo.py slippery --mirror              also show the arm live on your Cyberwave twin
  python scripts/demo.py --setup YOUR-WORKSPACE-SLUG    create the matching Cyberwave environment (once)
  python scripts/demo.py --compare                      check that Cyberwave's arm matches the simulated one
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from rehearsal import cyberwave as cw  # noqa: E402
from rehearsal.agent import METHODS, run  # noqa: E402
from rehearsal.scenarios import CAUSES, sample  # noqa: E402
from rehearsal.vlm import VLM  # noqa: E402

SAVED = Path(__file__).parents[1] / ".cyberwave.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cause", nargs="?", choices=CAUSES, default="slippery")
    ap.add_argument("--seed", type=int, default=2003)
    ap.add_argument("--method", choices=METHODS, default="rehearsal")
    ap.add_argument("--backend", choices=["cyberwave", "local"], default="cyberwave")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--setup", metavar="WORKSPACE")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.setup:
        ids = cw.setup(a.setup, sample(a.seed, a.cause).spec)
        SAVED.write_text(json.dumps(ids, indent=1))
        return print("Created", ids["slug"], "and saved its ids to", SAVED.name)
    ids = json.loads(SAVED.read_text()) if SAVED.exists() else None
    if (a.mirror or a.compare) and not ids:
        raise SystemExit("Run  python scripts/demo.py --setup YOUR-WORKSPACE-SLUG  first.")
    if a.compare:
        return print("Difference between the two arms:", cw.compare(ids["environment"], ids["twin"]))

    s = sample(a.seed, a.cause)
    print("Task:", s.instruction(), f"(hidden problem: {s.cause})")
    mirror, raised = cw.Mirror(ids["twin"]) if a.mirror else None, []

    def rehearsing(cell, rnd, fixes, beliefs, seen):
        v = rnd.get("vlm")
        if v:
            print("Something went wrong. The vision model says:", v["cause"], "-", v["seen"])
        if mirror:
            raised.append(cw.alert("Task failed, rehearsing a fix", v["seen"] if v else "", ids["environment"], ids["twin"]))

    def fixing(cell, rnd):
        for t in rnd.get("table", []):
            print(f"  practised {t['wins']}/{t['tries']}", t["fix"], "(the twin's own idea)" if t.get("from_twin") else "")
        print("Doing:", rnd["fix"])

    r = run(s, a.method, VLM(a.backend), hooks={"recorder": mirror, "on_rehearsal": rehearsing, "on_fix": fixing})
    if mirror:
        mirror.close()
        print(f"Mirrored to Cyberwave: {mirror.sent} joint updates, {mirror.errors} errors")
        if r["success"]:
            for x in raised:
                cw.resolve(x)
        elif r["asked_human"]:
            cw.alert("Robot needs a person", f"No fix worked often enough. {s.instruction()}", ids["environment"], ids["twin"], "error")
    print("Result:", "recovered" if r["success"] else "asked a person" if r["asked_human"] else "did not recover")


if __name__ == "__main__":
    main()
