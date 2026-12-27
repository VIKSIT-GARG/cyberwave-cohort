import { Stage } from "./stage.js";
import { CAUSE, STEP, fixText, say } from "./words.js";

const $ = (id) => document.getElementById(id), el = (tag, txt, cls) => { const e = document.createElement(tag); if (txt != null) e.textContent = txt; if (cls) e.className = cls; return e; };
const get = async (f) => { const r = await fetch(`data/${f}`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.json(); };
const cv = $("view");
let stage, ep, t = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, last = 0, shown = "", dirty = true;

function fit() {
  const b = cv.getBoundingClientRect(), wide = innerWidth > 820;
  stage.size(b.width, b.height, wide ? -b.width * 0.12 : 0, wide ? b.height * 0.03 : 0); dirty = true;
}
function panel(seg) {
  const key = ep.cause + seg.t0; if (key === shown) return; shown = key;
  const w = say(ep, seg), a = $("say"); a.replaceChildren(el("h2", w.h)); a.className = w.ok === undefined ? "" : w.ok ? "ok" : "no";
  if (w.image) { const i = el("img"); i.src = w.image; i.alt = "What the vision model was shown: before, after, and a front view"; a.append(i); }
  if (w.p) a.append(el("p", w.p));
  if (w.fixes) { const u = el("ul"); w.fixes.forEach((f) => u.append(el("li", fixText(f)))); a.append(el("p", "It suggests:"), u); }
}
function labels(ls) {
  const box = $("labels"), off = cv.offsetTop;
  while (box.children.length > ls.length) box.lastChild.remove();
  ls.forEach((l, i) => {
    const s = box.children[i] || box.appendChild(el("span")); if (!s.firstChild) s.append(el("b"), el("em"));
    s.className = l.best ? "best" : l.dim ? "dim" : ""; s.style.transform = `translate(${l.x}px,${l.y + off}px)`;
    s.firstChild.textContent = l.done ? `${l.wins} of ${l.of}` : "\u00a0"; s.lastChild.textContent = fixText(l.fix, true); s.lastChild.style.fontStyle = "normal";
  });
}
function bar() {
  const b = $("bar"); b.replaceChildren(); let prev = null;
  stage.plan.segs.forEach((s) => { const d = el("div", STEP[s.kind] === prev ? "" : STEP[s.kind], s.kind); prev = STEP[s.kind]; d.style.flex = `${s.dur} 1 0`; d.append(el("i")); b.append(d); });
  b.setAttribute("aria-valuemax", stage.plan.duration.toFixed(0));
}
function draw() {
  const o = stage.render(t); panel(o.seg); labels(o.labels);
  [...$("bar").children].forEach((d, i) => { const s = stage.plan.segs[i]; d.lastChild.style.width = `${100 * Math.min(1, Math.max(0, (t - s.t0) / s.dur))}%`; d.classList.toggle("now", s === o.seg); });
  $("bar").setAttribute("aria-valuenow", t.toFixed(0)); $("bar").setAttribute("aria-valuetext", STEP[o.seg.kind]);
}
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (playing && ep) { t += dt; if (t >= stage.plan.duration) { t = stage.plan.duration - 0.01; setPlay(false); } dirty = true; }
  if (dirty && ep) { dirty = false; draw(); }
  requestAnimationFrame(tick);
}
function setPlay(p) { playing = p; $("toggle").textContent = p ? "Pause" : t > (stage?.plan?.duration ?? 9) - 0.1 ? "Replay" : "Play"; }
async function choose(name) {
  [...$("pick").children].forEach((b) => b.setAttribute("aria-pressed", b.dataset.f === name));
  ep = null; const e = await get(name); stage.load(e); t = 0; shown = ""; bar(); fit(); ep = e; stage.orbit = { yaw: 0, pitch: 0 }; dirty = true;
}
const NAMES = { none: "Give up", retry: "Look again and retry", vlm: "Do what the vision model says", "vlm+rule": "The same, plus a clean-up rule", "random+twin": "Rehearse random fixes", rehearsal: "Rehearse the model's fixes" };
function results(r) {
  const box = $("results"), m = r.methods, pct = (x) => `${Math.round(100 * x)}%`;
  box.append(el("h2", r.headline), el("p", r.summary));
  const tb = el("table"), h = el("thead"), hr = el("tr"); ["After a failure, the robot can", "Recovered", "", ...Object.values(CAUSE), "Failed fixes", "Damaged", "Asked a person"].forEach((x) => hr.append(el("th", x))); h.append(hr);
  const b = el("tbody");
  for (const [k, v] of Object.entries(m)) {
    const tr = el("tr", null, k === "rehearsal" ? "ours" : ""), p = v.success / v.n, me = el("span", null, "meter"), i = el("i"), u = el("u");
    i.style.width = pct(p); u.style.left = pct(v.ci[0]); u.style.width = pct(v.ci[1] - v.ci[0]); me.append(i, u);
    const td = el("td"); td.append(me); tr.append(el("th", NAMES[k]), td, el("td", `${v.success} of ${v.n}`));
    for (const c of Object.keys(CAUSE)) tr.append(el("td", v.by_cause[c].join("/"))); tr.append(el("td", v.failed_fixes), el("td", v.damaged), el("td", v.asked_human)); b.append(tr);
  }
  tb.append(h, b); const s = el("div", null, "scroll"); s.append(tb); box.append(s, el("p", r.note));
}
async function start() {
  const [arm, list] = await Promise.all([get("arm.json"), get("episodes.json")]);
  stage = new Stage(cv, arm);
  list.forEach((e) => { const b = el("button", CAUSE[e.cause][0].toUpperCase() + CAUSE[e.cause].slice(1)); b.type = "button"; b.dataset.f = e.file; b.onclick = () => { choose(e.file); setPlay(true); }; $("pick").append(b); });
  await choose(list[0].file); addEventListener("resize", fit); setPlay(playing); requestAnimationFrame(tick);
  get("results.json").then(results).catch(() => $("results").remove());
}
$("toggle").onclick = () => { if (t > stage.plan.duration - 0.1) t = 0; setPlay(!playing); dirty = true; };
const seek = (e) => {
  const kids = [...$("bar").children]; let hit = kids.findIndex((d) => e.clientX <= d.getBoundingClientRect().right); if (hit < 0) hit = kids.length - 1;
  const r = kids[hit].getBoundingClientRect(), s = stage.plan.segs[hit]; t = s.t0 + s.dur * Math.min(0.999, Math.max(0, (e.clientX - r.left) / r.width)); dirty = true; setPlay(playing);
};
$("bar").onpointerdown = (e) => { e.currentTarget.setPointerCapture(e.pointerId); seek(e); };
$("bar").onpointermove = (e) => { if (e.buttons) seek(e); };
$("bar").onkeydown = (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { t = Math.min(stage.plan.duration - 0.01, Math.max(0, t + d)); dirty = true; e.preventDefault(); } };
cv.onpointermove = (e) => { if (!e.buttons || !stage) return; stage.orbit.yaw -= e.movementX * 0.006; stage.orbit.pitch -= e.movementY * 0.004; dirty = true; };
start().catch((e) => { $("say").append(el("h2", "The replay could not load."), el("p", `${e.message}. Open this page through a web server, not as a file.`)); });
