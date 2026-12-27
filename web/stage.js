// Draws one recorded episode at any moment t. Same t, same picture, so the page and the film share it.
import * as THREE from "three";

export const INK = "#13262d", BENCH = "#d5dee0", YELLOW = "#f5b400", TWIN = "#2c67d8", PASS = "#14804a", FAIL = "#c63a2b";
const NAMES = ["red", "green", "blue"], ITEM = { red: "#d92b2b", green: "#1f9d45", blue: "#2548cf" };
const BINS = { left: [0.125, 0.2], right: [0.125, -0.2] }, SX = 0.86, SY = 0.84, X0 = -1.15;
const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
const ease = (u) => { u = Math.min(1, Math.max(0, u)); return u * u * (3 - 2 * u); };
const M = () => new THREE.Matrix4();
const SPEED = 2.4; // rehearsals play faster than real time

function unpack(t) { return { n: t.n, fps: t.fps, a: new Int16Array(bytes(t.b64)), win: t.win }; }

export function plan(ep) {
  // Turn the recording into a list of moments: act, notice, understand, rehearse, correct.
  const segs = [], main = ep.main, F = main.fps;
  let t = 0, from = 0;
  const add = (kind, dur, x) => { segs.push({ kind, t0: t, t1: t + dur, dur, ...x }); t += dur; };
  ep.rounds.forEach((r, i) => {
    const trip = r.trip ?? r.at, w = r.at - trip;
    add(i ? "correct" : "act", (trip - from) / F, { round: i, f0: from, f1: trip });
    add("notice", Math.max(w / F, 3.4), { round: i, f0: trip, f1: r.at - 1 });
    add("understand", 9, { round: i, f0: r.at - 1, f1: r.at - 1 });
    const cols = r.table.length, k = r.table[0].tries;
    for (let c = 0; c < cols; c += 4) {
      const part = r.rollouts.slice(c * k, Math.min(cols, c + 4) * k);
      const n = Math.max(...part.map((p) => p.n));
      add("rehearse", n / part[0].fps / SPEED + 1.6, { round: i, f0: r.at - 1, f1: r.at - 1, c0: c, more: c > 0 });
    }
    add("choose", 3.6, { round: i, f0: r.at - 1, f1: r.at - 1 });
    from = r.fix_at ?? r.at;
  });
  if (from < main.n && ep.rounds.at(-1)?.fix_at !== undefined) add("correct", (main.n - from) / F, { round: ep.rounds.length - 1, f0: from, f1: main.n - 1 });
  add("done", 3.5, { round: ep.rounds.length - 1, f0: main.n - 1, f1: main.n - 1 });
  return { segs, duration: t };
}

export class Stage {
  constructor(canvas, arm, { pixelRatio } = {}) {
    this.r = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
    this.r.setPixelRatio(pixelRatio ?? Math.min(2, devicePixelRatio));
    this.r.shadowMap.enabled = true;
    this.r.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BENCH);
    this.scene.fog = new THREE.Fog(BENCH, 11, 26);
    this.cam = new THREE.PerspectiveCamera(32, 1, 0.05, 40);
    this.cam.up.set(0, 0, 1);
    this.orbit = { yaw: 0, pitch: 0 };
    this.shift = [0, 0];
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#9fb0b5", 1.9));
    const sun = new THREE.DirectionalLight("#fff4dc", 2.4);
    sun.position.set(0.7, -0.5, 1.4);
    sun.castShadow = true;
    Object.assign(sun.shadow.camera, { left: -0.6, right: 0.6, top: 0.6, bottom: -0.6, near: 0.2, far: 3 });
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.002;
    this.scene.add(sun);
    this.links = arm.links.map((l) => ({
      parent: l.parent, axis: l.axis && new THREE.Vector3(...l.axis),
      base: M().compose(new THREE.Vector3(...l.pos), new THREE.Quaternion(l.quat[1], l.quat[2], l.quat[3], l.quat[0]), new THREE.Vector3(1, 1, 1)),
      geo: [0, 1].map((lod) => l.parts.map((p) => {
        const g = new THREE.BufferGeometry(), v = new Int16Array(bytes(p.lod[lod].v));
        g.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(v, (x) => x / 1e5), 3));
        g.setIndex(new THREE.BufferAttribute(new Uint16Array(bytes(p.lod[lod].f)), 1));
        const flat = g.toNonIndexed(); flat.computeVertexNormals();
        return { g: flat, dark: p.dark };
      })),
    }));
    this.real = this.robots(1, false);
    this.unit = new THREE.BoxGeometry(1, 1, 1);
    this.ghosts = null;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.045, 0.0025, 8, 48), new THREE.MeshBasicMaterial({ color: FAIL, transparent: true, depthTest: false }));
    this.ring = ring; this.scene.add(ring);
  }

  inst(geo, mat, n, shadow) {
    const m = new THREE.InstancedMesh(geo, mat, n);
    m.frustumCulled = false; m.castShadow = m.receiveShadow = shadow;
    this.scene.add(m);
    return m;
  }

  robots(n, ghost) {
    const body = new THREE.MeshStandardMaterial(ghost ? { color: "#7fa6ee", roughness: 0.8 } : { color: YELLOW, roughness: 0.55 });
    const dark = new THREE.MeshStandardMaterial(ghost ? { color: "#3f6fcf", roughness: 0.8 } : { color: "#23292c", roughness: 0.5 });
    const box = new THREE.BoxGeometry(1, 1, 1), std = (c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.75 });
    const s = {
      n, ghost, arm: this.links.map((l) => l.geo[ghost ? 1 : 0].map((p) => this.inst(p.g, p.dark ? dark : body, n, !ghost))),
      items: Object.fromEntries(NAMES.map((c) => [c, this.inst(box, std(ITEM[c]), n, !ghost)])),
      table: this.inst(box, new THREE.MeshStandardMaterial({ color: ghost ? "#ffffff" : "#e9edec", roughness: 0.95 }), n, !ghost),
      bins: this.inst(box, std(ghost ? "#b9c9ea" : "#8fa0a6"), n * 10, !ghost),
      obst: this.inst(new THREE.CylinderGeometry(0.021, 0.021, 0.043, 24).rotateX(Math.PI / 2), std("#b833b8"), n, !ghost),
    };
    return s;
  }

  drop(s) {
    for (const m of [...s.arm.flat(), ...Object.values(s.items), s.table, s.bins, s.obst]) { this.scene.remove(m); m.dispose(); }
  }

  load(ep) {
    this.ep = ep;
    this.main = unpack(ep.main);
    this.plan = plan(ep);
    this.roll = ep.rounds.map((r) => r.rollouts.map(unpack));
    const most = Math.max(1, ...ep.rounds.map((r) => r.rollouts.length));
    if (this.ghosts) this.drop(this.ghosts);
    this.ghosts = this.robots(most, true);
    this.fixed(this.real, 0, 0, 0);
  }

  fixed(s, i, x, y, scale = 1) {
    // table, bins and obstacle for one cell
    const at = (cx, cy, cz, sx, sy, sz) => M().compose(new THREE.Vector3(x + cx, y + cy, cz), new THREE.Quaternion(), new THREE.Vector3(sx * scale || 1e-6, sy * scale || 1e-6, sz * scale || 1e-6));
    s.table.setMatrixAt(i, at(0.12, 0, -0.011, 0.56, 0.66, 0.02));
    let k = i * 10;
    for (const [bx, by] of Object.values(BINS)) {
      s.bins.setMatrixAt(k++, at(bx, by, 0.001, 0.11, 0.11, 0.002));
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) s.bins.setMatrixAt(k++, at(bx + dx * 0.055, by + dy * 0.055, 0.0175, dx ? 0.004 : 0.114, dx ? 0.114 : 0.004, 0.035));
    }
    const o = this.ep.obstacle;
    s.obst.setMatrixAt(i, o ? M().makeTranslation(x + BINS[o[0]][0] + o[1], y + BINS[o[0]][1] + o[2], 0.0235).scale(new THREE.Vector3(scale || 1e-6, scale || 1e-6, scale || 1e-6)) : M().makeScale(0, 0, 0));
    for (const m of [s.table, s.bins, s.obst]) m.instanceMatrix.needsUpdate = true;
  }

  pose(s, i, track, frame, x, y, show = true) {
    const w = 6 + 21, f = Math.max(0, Math.min(track.n - 1, frame)), a = Math.floor(f), b = Math.min(track.n - 1, a + 1), u = f - a, A = track.a;
    const root = M().makeTranslation(x, y, 0), world = [];
    const zero = M().makeScale(0, 0, 0);
    this.links.forEach((l, li) => {
      let m = l.base.clone();
      if (l.axis) { const j = li - 1; m.multiply(M().makeRotationAxis(l.axis, (A[a * w + j] * (1 - u) + A[b * w + j] * u) / 1e4)); }
      world[li] = (l.parent < 0 ? root : world[l.parent]).clone().multiply(m);
      for (const mesh of s.arm[li]) { mesh.setMatrixAt(i, show ? world[li] : zero); mesh.instanceMatrix.needsUpdate = true; }
    });
    NAMES.forEach((c, ci) => {
      const o = 6 + ci * 7, it = this.ep.items[c], mesh = s.items[c];
      let m = zero;
      if (show && it && A[a * w + o] !== -32768) {
        const at = (r) => { const q = r * w + o; return [new THREE.Vector3(A[q] / 1e4 + x, A[q + 1] / 1e4 + y, A[q + 2] / 1e4), new THREE.Quaternion(A[q + 4], A[q + 5], A[q + 6], A[q + 3]).normalize()]; };
        const [p0, q0] = at(a), [p1, q1] = at(b);
        m = M().compose(p0.lerp(p1, u), q0.slerp(q1, u), new THREE.Vector3(...it.half.map((h) => 2 * h)));
      }
      mesh.setMatrixAt(i, m); mesh.instanceMatrix.needsUpdate = true;
    });
    return world;
  }

  view(seg) {
    const cols = seg.round >= 0 && this.ep.rounds[seg.round] ? this.ep.rounds[seg.round].table.length : 4;
    const wide = this.cam.aspect;
    const pull = wide < 1 ? 1.75 : wide < 1.5 ? 1.2 : 1.08;
    if (seg.kind === "rehearse" || seg.kind === "choose") {
      const seen = seg.kind === "choose" ? cols : Math.min(cols, seg.c0 + 4), half = seen > 4 ? 1.9 : 1;
      return { p: [2.35 * half * pull, 0.45 * (half - 1), 3.0 * half * pull], q: [-2.0 - 0.7 * (half - 1), 0.45 * (half - 1), -0.1], y: 0 };
    }
    const near = { act: [0.98, -0.62, 0.62], notice: [0.74, -0.42, 0.42], understand: [0.92, -0.5, 0.6], correct: [0.98, -0.62, 0.62], done: [0.86, -0.5, 0.6] }[seg.kind];
    return { p: near.map((v) => v * pull), q: [0.1, 0, 0.06], y: 0 };
  }

  at(t) {
    const S = this.plan.segs;
    t = Math.max(0, Math.min(this.plan.duration - 1e-4, t));
    const i = S.findIndex((s) => t < s.t1), s = S[i];
    return { i, seg: s, local: t - s.t0, u: (t - s.t0) / s.dur };
  }

  render(t) {
    const { i, seg, local, u } = this.at(t);
    const hold = seg.kind === "notice" ? Math.min(1, (local * this.main.fps) / Math.max(1, seg.f1 - seg.f0)) : u;
    const away = (seg.kind === "rehearse" || seg.kind === "choose") && local > 0.9; // the real robot waits out of view
    const world = this.pose(this.real, 0, this.main, seg.f0 + (seg.f1 - seg.f0) * hold, 0, 0, !away);
    this.fixed(this.real, 0, 0, 0, away ? 0 : 1);
    // rehearsals
    const g = this.ghosts, r = this.ep.rounds[seg.round], rolls = this.roll[seg.round] || [], k = r?.table[0]?.tries ?? 6;
    const on = seg.kind === "rehearse" || seg.kind === "choose", cols = on ? (seg.kind === "choose" ? r.table.length : Math.min(r.table.length, seg.c0 + 4)) : 0;
    const best = r?.fix ? r.table.findIndex((x) => JSON.stringify(x.fix) === JSON.stringify(r.fix)) : -1;
    this.labels = [];
    const white = new THREE.Color("#dbe5f7"), pass = new THREE.Color("#53b67e"), fail = new THREE.Color("#de7a6c"), dim = new THREE.Color("#cfd8da");
    for (let n = 0; n < g.n; n++) {
      const c = Math.floor(n / k), row = n % k, live = n < rolls.length && c < cols, x = X0 - row * SX, y = (c - (cols - 1) / 2) * SY;
      const now = seg.kind === "rehearse" && c >= seg.c0, tr = rolls[n];
      const fr = now ? Math.max(0, local - 0.5) * SPEED * (tr?.fps ?? 12) : 1e9, over = live && fr >= tr.n - 1;
      const pop = live ? (now ? ease((local - row * 0.05) / 0.45) : 1) : 0;
      this.fixed(g, n, live ? x : 0, live ? y : -50, pop);
      this.pose(g, n, tr ?? this.main, fr, live ? x : 0, live ? y : -50, live && pop > 0.98);
      const col = !over ? white : seg.kind === "choose" && best >= 0 && c !== best ? dim : tr.win ? pass : fail;
      g.table.setColorAt(n, col);
    }
    if (g.table.instanceColor) g.table.instanceColor.needsUpdate = true;
    for (let c = 0; c < cols; c++) {
      const part = rolls.slice(c * k, (c + 1) * k), now = seg.kind === "rehearse" && c >= seg.c0;
      const fin = part.filter((p) => !now || Math.max(0, local - 0.5) * SPEED * p.fps >= p.n - 1);
      this.labels.push({ c, fix: r.table[c].fix, twin: !!r.table[c].from_twin, wins: fin.filter((p) => p.win).length, done: fin.length, of: k, best: seg.kind === "choose" && c === best, dim: seg.kind === "choose" && best >= 0 && c !== best, p: [X0 + 0.5, (c - (cols - 1) / 2) * SY, 0] });
    }
    // camera: glide from the previous moment's view
    const a = this.view(this.plan.segs[Math.max(0, i - 1)]), b = this.view(seg), e = ease(local / 1.3);
    const mix = (m, n) => new THREE.Vector3(...m).lerp(new THREE.Vector3(...n), e), q = mix(a.q, b.q), p = mix(a.p, b.p).sub(q);
    const sph = new THREE.Spherical().setFromVector3(new THREE.Vector3(p.y, p.z, p.x));
    sph.theta += this.orbit.yaw; sph.phi = Math.min(1.5, Math.max(0.15, sph.phi + this.orbit.pitch));
    const v = new THREE.Vector3().setFromSpherical(sph);
    this.cam.position.set(v.z, v.x, v.y).add(q);
    this.cam.lookAt(q);
    // grip-lost marker
    const lost = seg.kind === "notice" && r.trip !== null;
    this.ring.visible = lost && local < 2;
    if (this.ring.visible) {
      this.ring.position.setFromMatrixPosition(world[5].clone().multiply(M().makeTranslation(0.006, 0, -0.09)));
      this.ring.quaternion.copy(this.cam.quaternion); this.ring.scale.setScalar(0.7 + 0.7 * ease(local / 0.6)); this.ring.material.opacity = 1 - ease((local - 1) / 1);
    }
    this.r.render(this.scene, this.cam);
    return { seg, local, u, labels: this.labels.map((l) => ({ ...l, ...this.project(l.p) })) };
  }

  project(p) {
    const v = new THREE.Vector3(...p).project(this.cam);
    return { x: (v.x + 1) / 2 * this.w, y: (1 - v.y) / 2 * this.h };
  }

  size(w, h, dx = 0, dy = 0) {
    // dx, dy: move the picture's centre, to leave room for a text panel
    this.w = w; this.h = h;
    this.r.setSize(w, h, false);
    this.cam.aspect = (w - Math.abs(dx) * 2) / h;
    this.cam.aspect = w / h;
    if (dx || dy) this.cam.setViewOffset(w, h, dx, dy, w, h); else this.cam.clearViewOffset();
    this.cam.updateProjectionMatrix();
  }
}
