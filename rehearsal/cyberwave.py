"""The Cyberwave side: a matching digital twin in your workspace, mirrored live.

Plain HTTPS only, so it works behind firewalls that block MQTT.
Needs CYBERWAVE_API_KEY (Cyberwave dashboard, Profile, API Tokens).
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from .world import ARM, ASSETS, BINS, COLORS

BASE = os.environ.get("CYBERWAVE_BASE_URL", "https://api.cyberwave.com").rstrip("/") + "/api/v1"
MCP = os.environ.get("CYBERWAVE_MCP_URL", "https://mcp.cyberwave.com/mcp")
JOINTS = dict(zip([*ARM, "gripper"], ["_1", "_2", "_3", "_4", "_5", "_6"]))  # catalog names
# The catalog SO-101 is the same arm with its base turned a quarter turn and shifted.
TWIN_POS, TWIN_ROT = (0.0159, -0.0208, -0.0325), [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]  # w, x, y, z


def _open(req, timeout=100):
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers


def _headers(extra=None):
    return {"Authorization": f"Bearer {os.environ.get('CYBERWAVE_API_KEY', '')}", "Content-Type": "application/json",
            "User-Agent": "rehearsal", **(extra or {})}


def api(path, body=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    return json.loads(_open(urllib.request.Request(BASE + path, data, _headers(), method=method))[0] or b"null")


class Mcp:
    """Just enough of the Model Context Protocol to call Cyberwave's hosted tools."""

    def __init__(self):
        self.extra = {"Accept": "application/json, text/event-stream"}
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "rehearsal", "version": "1"}})
        self._rpc("notifications/initialized", notify=True)

    def _rpc(self, method, params=None, notify=False):
        body = {"jsonrpc": "2.0", "method": method} | ({"params": params} if params else {}) | ({} if notify else {"id": 1})
        raw, head = _open(urllib.request.Request(MCP, json.dumps(body).encode(), _headers(self.extra)))
        if head.get("mcp-session-id"):
            self.extra["Mcp-Session-Id"] = head["mcp-session-id"]
        for line in raw.decode().splitlines():
            if line.startswith("data:"):
                return json.loads(line[5:])
        return json.loads(raw) if raw.strip() else None

    def call(self, tool, **args):
        r = self._rpc("tools/call", {"name": tool, "arguments": args})
        if "error" in r or r["result"].get("isError"):
            raise RuntimeError(f"{tool}: {json.dumps(r)[:400]}")
        return r["result"].get("structuredContent") or json.loads(r["result"]["content"][0]["text"])


def _box(name, size, pos, color, yaw=0.0, fixed=True):
    return {"op": "create", "kind": "procedural_primitive", "id": name, "name": name, "template_key": "cyberwave/box",
            "parameters": {"width": size[0], "depth": size[1], "height": size[2], "color": color, "material": "matte"},
            "position": list(pos), "rotation": [0, 0, yaw], "fixed_base": fixed}


def hexcolor(rgb):
    return "#%02x%02x%02x" % tuple(int(255 * c) for c in rgb)


def setup(workspace: str, spec, name="Rehearsal") -> dict:
    """Create a private environment holding the SO-101, both bins and the items. Returns its ids."""
    m = Mcp()
    env = m.call("cw_create_environment", name=name, workspace_slug=workspace, visibility="private", execute=True,
                 description="SO-101 sorting cell that practises error fixes in a digital twin first.")["environment"]
    ops = [{"op": "create", "kind": "twin", "registry_id": "the-robot-studio/so101", "name": "Rehearsal SO-101",
            "position": list(TWIN_POS), "rotation": TWIN_ROT, "fixed_base": True}]
    for b, (x, y) in BINS.items():
        ops.append(_box(f"bin-{b}-floor", (0.11, 0.11, 0.002), (x, y, 0.001), "#6b7380"))
        for i, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
            ops.append(_box(f"bin-{b}-wall-{i}", (0.004, 0.114, 0.035) if dx else (0.114, 0.004, 0.035),
                            (x + dx * 0.055, y + dy * 0.055, 0.0175), "#8c949e"))
    for it in spec.items:
        ops.append(_box(f"item-{it.color}", [2 * h for h in it.half], (*it.xy, it.half[2]), hexcolor(COLORS[it.color]),
                        it.yaw, fixed=False))
    for i, op in enumerate(ops[1:]):  # Cyberwave floats ids above the objects, so keep them very short
        op["id"] = op["name"] = f"{i + 1}."
    m.call("cw_edit_environment", environment_slug=env["slug"], operations=ops, render_preview=False)
    return {"environment": env["uuid"], "slug": env["slug"], "twin": arm_in(env["uuid"])}


def arm_in(environment: str) -> str:
    return next(t["uuid"] for t in api(f"/environments/{environment}/twins") if "SO-101" in t["name"])


def exported_model(environment: str) -> mujoco.MjModel:
    """The environment as a MuJoCo model, exported by Cyberwave."""
    for _ in range(40):
        r = api(f"/environments/{environment}/mujoco-scene")
        if r.get("url"):
            break
        time.sleep(3)
    else:
        raise TimeoutError("Cyberwave has not finished exporting the scene")
    z = zipfile.ZipFile(io.BytesIO(_open(urllib.request.Request(r["url"]))[0]))
    files = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    xml = next(n for n in files if n.endswith("mujoco_scene.xml"))
    root = xml.rsplit("/", 1)[0] + "/" if "/" in xml else ""
    return mujoco.MjModel.from_xml_string(files[xml].decode(), {n[len(root):]: b for n, b in files.items() if n != xml})


def compare(environment: str, twin: str, poses=200) -> dict:
    """How far apart are Cyberwave's arm and ours, over random joint angles? Millimetres."""
    a = exported_model(environment)
    b = mujoco.MjModel.from_xml_path(str(ASSETS / "so101_new_calib.xml"))
    da, db, rng, gaps = mujoco.MjData(a), mujoco.MjData(b), np.random.default_rng(0), []
    pre = twin.replace("-", "") + "__"
    for _ in range(poses):
        for ours, theirs in JOINTS.items():
            q = rng.uniform(-1.4, 1.4) if ours != "gripper" else rng.uniform(0, 1.4)
            da.joint(pre + theirs).qpos, db.joint(ours).qpos = q, q
        mujoco.mj_kinematics(a, da)
        mujoco.mj_kinematics(b, db)
        for ours in ("wrist_flex", "wrist_roll", "gripper"):
            pa = da.xpos[a.jnt_bodyid[a.joint(pre + JOINTS[ours]).id]]
            gaps.append(np.linalg.norm(pa - db.xpos[b.jnt_bodyid[b.joint(ours).id]]))
    return {"poses": poses, "mean_mm": round(1000 * float(np.mean(gaps)), 2), "max_mm": round(1000 * float(np.max(gaps)), 2)}


class Mirror:
    """Recorder that shows the robot's joint angles on its Cyberwave twin as it moves."""

    def __init__(self, twin: str, every=0.25):
        self.twin, self.every, self.next, self.last = twin, every, 0.0, {}
        self.pool, self.busy, self.sent, self.errors = ThreadPoolExecutor(6), [], 0, 0

    def _put(self, joint, q):
        try:
            api(f"/twins/{self.twin}/joints/{joint}/state", {"position": round(q, 4)}, "PUT")
            self.sent += 1
        except urllib.error.URLError:
            self.errors += 1

    def tick(self, cell):
        if cell.d.time < self.next:
            return
        self.next = cell.d.time + self.every
        for f in self.busy:  # never run ahead of the twin
            f.result()
        now = dict(zip(JOINTS.values(), [*cell.d.qpos[cell.qadr], cell.d.qpos[cell.gadr]]))
        self.busy = [self.pool.submit(self._put, j, float(q)) for j, q in now.items()
                     if abs(q - self.last.get(j, 9)) > 0.005]
        self.last = now

    def close(self):
        for f in self.busy:
            f.result()
        self.pool.shutdown()


def alert(name, text, environment, twin, severity="warning") -> str:
    """Raise an alert on the twin, so a person sees it in Cyberwave. Returns its id."""
    return api("/alerts", {"name": name, "description": text, "severity": severity, "alert_type": "rehearsal",
                           "environment_uuid": environment, "twin_uuid": twin})["uuid"]


def resolve(alert_id):
    api(f"/alerts/{alert_id}/resolve", {}, "POST")
