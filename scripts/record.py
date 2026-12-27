"""Record episodes for the web replay: the real run, plus every rehearsal in the twin.

  python scripts/record.py model
  python scripts/record.py episode slippery 2003 --backend cyberwave
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from rehearsal.agent import run  # noqa: E402
from rehearsal.scenarios import sample  # noqa: E402
from rehearsal.twin import goal_met  # noqa: E402
from rehearsal.vlm import VLM  # noqa: E402
from rehearsal.world import ASSETS, BINS, COLORS  # noqa: E402

OUT = Path(__file__).parents[1] / "docs" / "data"
NAMES = list(COLORS)
MISSING = -32768


class Track:
    """Joint angles and item poses at a fixed rate, packed as 16-bit integers."""

    def __init__(self, fps):
        self.dt, self.next, self.rows, self.trip = 1 / fps, 0.0, [], None

    def tick(self, cell):
        if cell.tripped and self.trip is None:
            self.trip = len(self.rows)
        if cell.d.time < self.next:
            return
        self.next += self.dt
        row = [*cell.d.qpos[cell.qadr] * 1e4, cell.d.qpos[cell.gadr] * 1e4]
        have = {i.color for i in cell.spec.items}
        for n in NAMES:
            if n in have:
                p, q = cell.d.body(n).xpos, cell.d.body(n).xquat
                row += [*np.clip(p, -3, 3) * 1e4, *q * 3e4]
            else:
                row += [MISSING] * 7
        self.rows.append(np.round(row).astype(np.int16))

    def pack(self):
        a = np.array(self.rows, dtype="<i2").reshape(-1, 6 + 7 * len(NAMES))
        return {"n": len(a), "fps": round(1 / self.dt), "b64": base64.b64encode(a.tobytes()).decode()}


def jpeg(img):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=84)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def episode(cause, seed, backend):
    s = sample(seed, cause)
    main, rounds, state = Track(25), [], {"prev": None}

    class Watch(VLM):
        def ask(self, prompt, image, *a, **k):
            state["image"] = jpeg(image)
            return super().ask(prompt, image, *a, **k)

    def finish():
        if state["prev"]:
            cell, track, r = state["prev"]
            r["rollouts"].append({"win": bool(goal_met(cell, s.target, s.bin)), **track.pack()})
            state["prev"] = None

    def on_rehearsal(cell, rnd, fixes, beliefs, seen):
        rounds.append({"at": len(main.rows), "trip": main.trip, "image": state.pop("image", None), "rollouts": []})

    def on_rollout(cell, fi, ki):
        finish()
        t = Track(12)
        cell.recorder = t
        state["prev"] = (cell, t, rounds[-1])

    def on_fix(cell, rnd):
        finish()
        rounds[-1]["fix_at"] = len(main.rows)
        main.trip = None

    rec = run(s, "rehearsal", Watch(backend), hooks={"recorder": main, "on_rehearsal": on_rehearsal,
                                                     "on_rollout": on_rollout, "on_fix": on_fix})
    finish()
    for r, x in zip(rounds, rec["rounds"]):
        r |= {k: v for k, v in x.items()}
    rec["rounds"] = rounds
    rec |= {"target": s.target, "bin": s.bin, "main": main.pack(), "obstacle": s.spec.obstacle,
            "items": {i.color: {"shape": i.shape, "half": i.half} for i in s.spec.items}, "backend": backend}
    p = OUT / f"{cause}-{seed}.json"
    p.write_text(json.dumps(rec, default=float, separators=(",", ":")))
    print(p.name, f"{p.stat().st_size / 1e6:.2f} MB", "success", rec["success"], "rounds", len(rounds),
          [[f"{t['wins']}/{t['tries']}" for t in r.get("table", [])] for r in rounds])


def model():
    """The arm as a light kinematic tree with simplified meshes, one mesh per link."""
    import fast_simplification
    m = mujoco.MjModel.from_xml_path(str(ASSETS / "so101_new_calib.xml"))
    links = []
    for b in range(1, m.nbody):
        j = m.body_jntadr[b]
        parts = []
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] and m.geom_group[g] == 3:
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            v = v @ R.reshape(3, 3).T + m.geom_pos[g]
            dark = float(np.mean(m.geom_rgba[g][:3] if m.geom_matid[g] < 0 else m.mat_rgba[m.geom_matid[g]][:3])) < 0.35
            lod = []
            for want in (2600, 420):
                # weld first, so the simplifier sees a connected surface
                key, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True)
                pts, tri = key.astype(np.float32), inv.reshape(-1)[f].astype(np.int32)
                if len(tri) > want:
                    pts, tri = fast_simplification.simplify(pts, tri, 1 - want / len(tri))
                lod.append({"v": base64.b64encode(np.round(pts * 1e5).astype("<i2").tobytes()).decode(),
                            "f": base64.b64encode(tri.astype("<u2").tobytes()).decode()})
            parts.append({"dark": dark, "lod": lod})
        links.append({"name": m.body(b).name, "parent": int(m.body_parentid[b]) - 1, "pos": m.body_pos[b].tolist(),
                      "quat": m.body_quat[b].tolist(), "axis": m.jnt_axis[j].tolist() if j >= 0 else None,
                      "parts": parts})
    p = OUT / "arm.json"
    p.write_text(json.dumps({"links": links, "bins": BINS, "colors": COLORS}, separators=(",", ":")))
    print(p.name, f"{p.stat().st_size / 1e6:.2f} MB", [(x["name"], x["parent"], x["axis"], [q["dark"] for q in x["parts"]]) for x in links])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("model")
    e = sub.add_parser("episode")
    e.add_argument("cause")
    e.add_argument("seed", type=int)
    e.add_argument("--backend", default="cyberwave")
    a = ap.parse_args()
    model() if a.cmd == "model" else episode(a.cause, a.seed, a.backend)
