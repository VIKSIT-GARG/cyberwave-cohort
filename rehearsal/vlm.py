"""The slow half: a vision-language model looks at what happened and proposes fixes.

Two interchangeable backends return the same JSON:
  cyberwave  a hosted model from the Cyberwave catalog (Gemini Robotics ER by default)
  local      any OpenAI-compatible server, e.g. llama.cpp running Qwen3-VL on a CPU
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .scenarios import CAUSES

CAUSE_TEXT = {
    "slippery": "the item slid out of the gripper because its surface is slick",
    "unbalanced": "the item is heavy or its weight sits at one end, so it tipped or swung out of the gripper",
    "moved": "the item was no longer where the robot expected, so the gripper closed on nothing",
    "blocked": "something was already in the bin, in the way",
    "wrong_item": "the robot picked up a different item from the one it was asked for",
}
GRIP, SPEED, ALONG = ["gentle", "medium", "firm", "max"], ["slow", "normal", "fast"], [-16, 0, 16]
SPOT = ["centre", "front", "back", "left", "right"]
REMOVE = ["none", "red", "green", "blue"]
FIX = {"type": "object", "additionalProperties": False,
       "properties": {"grip": {"enum": GRIP}, "speed": {"enum": SPEED}, "along_mm": {"enum": ALONG},
                      "spot": {"enum": SPOT}, "remove_first": {"enum": REMOVE}},
       "required": ["grip", "speed", "along_mm", "spot", "remove_first"]}
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"seen": {"type": "string", "maxLength": 260}, "cause": {"enum": CAUSES},
                         "fixes": {"type": "array", "items": FIX, "minItems": 4, "maxItems": 4}},
          "required": ["seen", "cause", "fixes"]}

RULES = f"""You are the error-recovery brain of a small robot arm (SO-101) sorting items into two bins.

The picture has three panels: BEFORE (from above, before the attempt), AFTER (from above, now) and AFTER, FRONT VIEW. In the views from above the left bin is at the top, the right bin at the bottom, and the robot base is on the left.

Decide the most likely cause of the failure:
{chr(10).join(f"- {c}: {CAUSE_TEXT[c]}" for c in CAUSES)}

Then propose 4 fixes that are clearly different from each other, best first. Each fix sets:
- grip: gentle, medium, firm or max. Stronger holds better, but max can damage items.
- speed: slow, normal or fast, while carrying.
- along_mm: move the grasp point along a long item: -16, 0 or 16. Use 0 for cubes.
- spot: where in the bin to let go: centre, front (away from the robot), back (towards the robot), left (up in the view from above) or right (down). Use it to avoid an obstacle.
- remove_first: colour of a wrong item that is sitting in the target bin and must be taken out first, or none.

Reply with JSON only: {{"seen": "one or two sentences on what the pictures show", "cause": "...", "fixes": [{{"grip": "...", "speed": "...", "along_mm": 0, "spot": "...", "remove_first": "none"}}, ...]}}"""

CASE = """TASK: {instruction}
WHAT THE ROBOT DID: it {did}
WHAT ITS SENSORS SAY: {sensors}
{history}"""


def panel(before, after, front) -> Image.Image:
    out = Image.new("RGB", (1056, 292), "white")
    for i, (img, name) in enumerate([(before, "BEFORE"), (after, "AFTER"), (front, "AFTER, FRONT VIEW")]):
        out.paste(Image.fromarray(img).resize((352, 264)), (i * 352, 28))
        ImageDraw.Draw(out).text((i * 352 + 8, 8), name, fill="black")
    return out


def _post(url, body, headers=None, timeout=300):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "rehearsal", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _clean(obj) -> dict:
    """Hold a model's answer to the schema instead of trusting it."""
    if obj.get("cause") not in CAUSES:
        raise ValueError(f"unknown cause {obj.get('cause')!r}")
    fixes = []
    for f in obj.get("fixes", []):
        g = {"grip": f.get("grip"), "speed": f.get("speed"), "spot": f.get("spot", "centre"),
             "remove_first": f.get("remove_first") or "none"}
        try:
            g["along_mm"] = min(ALONG, key=lambda a: abs(a - float(f.get("along_mm", 0))))
        except (TypeError, ValueError):
            continue
        if g["grip"] in GRIP and g["speed"] in SPEED and g["spot"] in SPOT and g["remove_first"] in REMOVE \
                and g not in fixes:
            fixes.append(g)
    if not fixes:
        raise ValueError("no usable fix")
    return {"seen": str(obj.get("seen", ""))[:400], "cause": obj["cause"], "fixes": fixes[:4]}


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in the reply")
    return _clean(json.loads(m.group(0)))


class VLM:
    def __init__(self, backend=None, cache="runs/vlm_cache"):
        self.backend = backend or os.environ.get("REHEARSAL_VLM", "cyberwave")
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.name = {"cyberwave": os.environ.get("CYBERWAVE_MODEL", "google/models/gemini-robotics-er-16"),
                     "local": os.environ.get("LOCAL_VLM_NAME", "Qwen3-VL-4B-Instruct Q4 (llama.cpp, CPU)")}[self.backend]

    def ask(self, prompt: str, image: Image.Image) -> dict:
        buf = io.BytesIO()
        image.save(buf, "PNG")
        key = hashlib.sha256(self.name.encode() + RULES.encode() + prompt.encode() + np.asarray(image).tobytes()).hexdigest()[:24]
        f = self.cache / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        b64, err = base64.b64encode(buf.getvalue()).decode(), None
        for attempt in range(3):
            t = time.time()
            try:
                out = parse(getattr(self, f"_{self.backend}")(prompt, b64, attempt))
                out |= {"seconds": round(time.time() - t, 2), "model": self.name}
                f.write_text(json.dumps(out))
                return out
            except (ValueError, KeyError) as e:  # malformed answer: ask again
                err = e
        raise RuntimeError(f"{self.name} gave no usable answer: {err}")

    def _local(self, prompt, b64, attempt):
        r = _post(os.environ.get("LOCAL_VLM_URL", "http://127.0.0.1:8091") + "/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": RULES},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt}]}],
            "temperature": 0.0 if attempt == 0 else 0.4, "seed": attempt, "max_tokens": 600,
            "response_format": {"type": "json_schema", "json_schema": {"name": "diagnosis", "schema": SCHEMA}}},
            timeout=900)
        return r["choices"][0]["message"]["content"]

    def _cyberwave(self, prompt, b64, attempt):
        base = os.environ.get("CYBERWAVE_BASE_URL", "https://api.cyberwave.com").rstrip("/") + "/api/v1"
        head = {"Authorization": f"Bearer {os.environ.get('CYBERWAVE_API_KEY', '')}"}
        if not hasattr(self, "uuid"):
            req = urllib.request.Request(base + "/mlmodels", headers={**head, "User-Agent": "rehearsal"})
            with urllib.request.urlopen(req, timeout=60) as r:
                self.uuid = next(m["uuid"] for m in json.load(r) if m["slug"] == self.name)
        r = _post(f"{base}/mlmodels/{self.uuid}/run", {"prompt": RULES + "\n\n" + prompt, "image_base64": b64}, head)
        return _text(r)


def _text(r) -> str:
    """Longest string holding JSON-looking content anywhere in the provider's reply."""
    found = []

    def walk(x):
        if isinstance(x, str):
            found.append(x)
        elif isinstance(x, dict):
            if "cause" in x and "fixes" in x:
                found.append(json.dumps(x))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(r)
    return max((s for s in found if '"cause"' in s), key=len, default="")
