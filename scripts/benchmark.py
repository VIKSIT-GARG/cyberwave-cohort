"""Compare six ways of recovering on identical failures. Resumable: finished runs are skipped.

  python scripts/benchmark.py run --per-cause 20 --backend cyberwave --out results/cyberwave.jsonl
  python scripts/benchmark.py table results/cyberwave.jsonl
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from rehearsal.agent import METHODS, run  # noqa: E402
from rehearsal.scenarios import CAUSES, sample  # noqa: E402
from rehearsal.vlm import VLM  # noqa: E402

FIRST_SEED = 3000  # other seeds were used during development


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def first(job):
    cause, seed = job
    r = run(sample(seed, cause), "none")
    return cause, seed, r["first_ok"], r["success"]


def one(job):
    cause, seed, methods, backend = job
    out = []
    for m in methods:
        try:
            out.append(run(sample(seed, cause), m, VLM(backend)))
        except Exception as e:  # recorded, never hidden
            out.append({"seed": seed, "cause": cause, "method": m, "error": f"{type(e).__name__}: {e}"})
    return out


def go(a):
    out = Path(a.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    with Pool(a.workers) as p:
        cand = p.map(first, [(c, FIRST_SEED + i) for i in range(int(a.per_cause * 2.6)) for c in CAUSES], chunksize=2)
    chosen, meta = [], {}
    for c in CAUSES:
        rows = [r for r in cand if r[0] == c]
        failed = [r for r in rows if not r[2] and not r[3]][: a.per_cause]
        meta[c] = {"tried": len(rows), "failed_and_noticed": sum(not r[2] and not r[3] for r in rows),
                   "failed_unnoticed": sum(bool(r[2] and not r[3]) for r in rows), "used": len(failed)}
        chosen += [(i, c, r[1]) for i, r in enumerate(failed)]
    out.with_suffix(".selection.json").write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)
    done = {(r["cause"], r["seed"], r["method"]) for r in map(json.loads, out.read_text().splitlines())
            if "error" not in r} if out.exists() else set()
    jobs = []
    for _, c, s in sorted(chosen):
        left = [m for m in a.methods.split(",") if (c, s, m) not in done]
        if left:
            jobs.append((c, s, left, a.backend))
    with Pool(a.workers, maxtasksperchild=4) as p, out.open("a") as f:
        for i, rows in enumerate(p.imap_unordered(one, jobs)):
            for r in rows:
                f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            print(i + 1, "/", len(jobs), rows[0]["cause"], {r["method"]: r.get("success", r.get("error")) for r in rows}, flush=True)


def summarise(path):
    latest = {}
    for r in map(json.loads, Path(path).read_text().splitlines()):
        latest[(r["cause"], r["seed"], r["method"])] = r
    rows = [r for r in latest.values() if "error" not in r]
    full = {(r["cause"], r["seed"]) for r in rows}
    full = {k for k in full if all((*k, m) in latest and "error" not in latest[(*k, m)] for m in METHODS)}
    rows = [r for r in rows if (r["cause"], r["seed"]) in full]
    s = {"scenarios": len(full), "errors": len(latest) - sum("error" not in r for r in latest.values()), "methods": {}}
    for m in METHODS:
        mr = [r for r in rows if r["method"] == m]
        k, n = sum(r["success"] for r in mr), len(mr)
        s["methods"][m] = {"success": k, "n": n, "ci": wilson(k, n),
                           "by_cause": {c: [sum(r["success"] for r in mr if r["cause"] == c),
                                            sum(r["cause"] == c for r in mr)] for c in CAUSES},
                           "damaged": int(sum(r["damaged"] for r in mr)), "asked_human": sum(r["asked_human"] for r in mr),
                           "failed_fixes": sum(len([x for x in r["rounds"] if x.get("fix")]) - bool(r["success"]) for r in mr),
                           "wrongly_believes_done": sum(r["believes_done"] and not r["success"] for r in mr)}
    v = {(r["cause"], r["seed"]): r for r in rows if r["method"] == "rehearsal"}
    d = [(c, r["rounds"][0]["vlm"]["cause"]) for (c, _), r in v.items() if r["rounds"] and "vlm" in r["rounds"][0]]
    s["diagnosis"] = {"right": sum(a == b for a, b in d), "n": len(d), "confusion": {}}
    for a, b in d:
        s["diagnosis"]["confusion"].setdefault(a, {}).setdefault(b, 0)
        s["diagnosis"]["confusion"][a][b] += 1
    return s


def table(path):
    s = summarise(path)
    print(f"{s['scenarios']} failures, errors {s['errors']}\n")
    print("| Method | Recovered | 95% interval | " + " | ".join(CAUSES) + " | Failed fixes on the robot | Items damaged | Asked a person |")
    print("|---" * (6 + len(CAUSES)) + "|")
    for m, r in s["methods"].items():
        lo, hi = r["ci"]
        print(f"| {m} | {r['success']}/{r['n']} ({r['success'] / max(1, r['n']):.0%}) | {lo:.0%} to {hi:.0%} | "
              + " | ".join(f"{a}/{b}" for a, b in r["by_cause"].values()) + f" | {r['failed_fixes']} | {r['damaged']} | {r['asked_human']} |")
    print("\nVLM diagnosis right on the first look:", s["diagnosis"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--per-cause", type=int, default=20)
    r.add_argument("--backend", default="cyberwave")
    r.add_argument("--methods", default=",".join(METHODS))
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--out", default="results/run.jsonl")
    t = sub.add_parser("table")
    t.add_argument("path")
    e = sub.add_parser("export", help="write the numbers the web page shows")
    e.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "export":
        page = Path(__file__).parents[1] / "docs" / "data" / "results.json"
        words = {k: v for k, v in json.loads(page.read_text()).items() if k in ("headline", "summary", "note")} if page.exists() else {}
        page.write_text(json.dumps(words | summarise(a.path), indent=1, default=float))
    else:
        go(a) if a.cmd == "run" else table(a.path)
