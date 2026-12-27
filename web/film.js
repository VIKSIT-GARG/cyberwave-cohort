// The demo film. Drawn from the same recordings as the page: window.film.seek(seconds) shows one moment.
import { Stage } from "./stage.js";
import { CAUSE, STEP, fixText, say } from "./words.js";
const $ = (i) => document.getElementById(i), el = (t, x, c) => { const e = document.createElement(t); if (x != null) e.textContent = x; if (c) e.className = c; return e; };
const get = async (f) => (await fetch(`data/${f}`)).json();
const NAMES = { none: "Give up", retry: "Look again and retry", vlm: "Do what the vision model says", "vlm+rule": "The same, plus a clean-up rule", "random+twin": "Rehearse random fixes", rehearsal: "Rehearse the model's fixes" };
let stage, scenes = [], total = 0, loaded = null, shown = null;
function card(s) {
  const c = $("card"); c.replaceChildren();
  if (s.title) c.append(el("h1", s.title)); if (s.h) { const h = el("h2", s.h); if (s.img) h.style.maxWidth = "11em"; c.append(h); }
  if (s.results) {
    const tb = el("table"), b = el("tbody");
    for (const [k, v] of Object.entries(s.results.methods)) { const p = v.success / v.n, r = el("tr", null, k === "rehearsal" ? "ours" : ""), m = el("span", null, "meter"), i = el("i"), u = el("u"); i.style.width = `${100 * p}%`; u.style.left = `${100 * v.ci[0]}%`; u.style.width = `${100 * (v.ci[1] - v.ci[0])}%`; m.append(i, u); const d = el("td"); d.append(m); r.append(el("th", NAMES[k]), d, el("td", `${v.success} of ${v.n}`), el("td", v.failed_fixes)); b.append(r); }
    const hd = el("thead"), hr = el("tr"); ["After a failure, the robot can", "Recovered", "", "Failed fixes on the robot"].forEach((x) => hr.append(el("th", x))); hd.append(hr); tb.append(hd);
    tb.append(b); c.append(tb);
  }
  (s.p || []).forEach((x) => { const p = el("p", x); if (s.img) p.style.maxWidth = "19.5em"; c.append(p); });
  if (s.img) { const i = el("img"); i.src = s.img; c.append(i); }
}
function seek(t) {
  let i = scenes.findIndex((s) => t < s.t1); if (i < 0) i = scenes.length - 1; const s = scenes[i], local = t - s.t0;
  $("card").hidden = !s.card; if (s.card) { if (shown !== s) { card(s.card); shown = s; } return; }
  if (loaded !== s.ep) { stage.load(s.ep); loaded = s.ep; }
  // some moments play faster in the film, and the screen says so
  let rest = local, k = 0; const S = stage.plan.segs; while (k < S.length - 1 && rest >= S[k].dur / s.rate(S[k])) rest -= S[k].dur / s.rate(S[k++]);
  const o = stage.render(S[k].t0 + Math.min(S[k].dur - 1e-3, rest * s.rate(S[k]))), key = s.t0 + ":" + k;
  if (shown !== key) {
    shown = key; const w = say(s.ep, S[k]), a = $("say"); a.replaceChildren(el("h2", w.h)); a.className = w.ok === undefined ? "" : w.ok ? "ok" : "no";
    if (w.image) { const im = el("img"); im.src = w.image; a.append(im); } if (w.p) a.append(el("p", w.p));
    if (w.fixes) { const u = el("ul"); w.fixes.forEach((f) => u.append(el("li", fixText(f)))); a.append(u); }
    $("steps").replaceChildren(...["Act", "Notice", "Understand", "Rehearse", "Correct"].map((x) => el(STEP[S[k].kind] === x ? "b" : "span", x)));
    const r = S[k].kind === "rehearse" ? 2.4 * s.rate(S[k]) : ["act", "correct"].includes(S[k].kind) ? s.rate(S[k]) : 1; $("rate").textContent = r > 1 ? `Shown ${+r.toFixed(1)} times faster` : "";
  }
  const box = $("labels"); while (box.children.length > o.labels.length) box.lastChild.remove();
  o.labels.forEach((l, j) => { const e = box.children[j] || box.appendChild(el("span")); if (!e.firstChild) e.append(el("b"), el("span")); e.lastChild.style.cssText = "position:static;margin:0;width:auto;font-size:inherit"; e.className = l.best ? "best" : l.dim ? "dim" : ""; e.style.transform = `translate(${l.x}px,${l.y}px)`; e.firstChild.textContent = l.done ? `${l.wins} of ${l.of}` : "\u00a0"; e.lastChild.textContent = fixText(l.fix, true); });
}
(async () => {
  const [arm, f, res] = await Promise.all([get("arm.json"), get("film.json"), get("results.json").catch(() => null)]);
  stage = new Stage($("view"), arm, { pixelRatio: 1 });
  for (const s of f.scenes) {
    const x = { t0: total };
    if (s.episode) {
      x.ep = await get(s.episode); stage.load(x.ep); loaded = x.ep;
      x.rate = (g) => ({ act: s.act ?? 1.6, correct: s.correct ?? 1.6, rehearse: s.rehearse ?? 1, understand: s.understand ?? 1 }[g.kind] ?? 1);
      x.dur = stage.plan.segs.reduce((a, g) => a + g.dur / x.rate(g), 0);
    } else { x.card = { ...s, results: s.results ? res : null }; x.dur = s.seconds; }
    total += x.dur; x.t1 = total; scenes.push(x);
  }
  stage.size(innerWidth, innerHeight, -innerWidth * 0.12, innerHeight * 0.02);
  await document.fonts.ready; seek(0); window.film = { duration: total, seek, scenes: scenes.map((s) => [s.t0, s.dur]) };
})();
