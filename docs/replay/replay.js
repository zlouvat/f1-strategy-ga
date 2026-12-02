// replay.js -- 3D broadcast-style replay of a real Grand Prix with the GA's plan as a ghost car.
//
// Data: docs/replay/data/<race>.json, written by `python run_real_race.py --export-replay`.
// Real cars replay their real lap-end times; the ghost replays its simulated lap-end times.
// Within a lap every car follows the reference lap's progress profile (slow in corners,
// fast on straights). Pit stops run through a pit lane beside the main straight.
//
// Everything on screen is a pure function of the video time (renderAt(v)), so the video
// recorder (tools/replay-recorder/record.mjs) can render any frame on its own.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const RACES = {
  '2024_spanish_grand_prix': '2024 Spanish GP',
  '2024_italian_grand_prix': '2024 Italian GP',
};
const params = new URLSearchParams(location.search);
const RECORD = params.has('record');
const RACE_ID = RACES[params.get('race')] ? params.get('race') : '2024_spanish_grand_prix';

const INTRO = 6.0;          // s of video before lights out
const OUTRO = 9.0;          // s of video after the winner finishes
const TOTAL = 180.0;        // s of video in all
const ELEV = 2.0;           // elevation exaggeration
const CAR_SCALE = 2.4;      // cars are drawn larger than life so they can be seen from the air
const TRACK_W = 14;         // m
const PIT_IN = 0.965, PIT_OUT = 0.045, PIT_SIDE = 20;   // pit lane: lap fractions and lateral offset (m)
const SAMPLES = 4000;
const TRAIL = 40;           // points in the ghost's light trail

const $ = id => document.getElementById(id);
const fmtClock = s => { s = Math.max(0, s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = Math.floor(s % 60); return h ? `${h}:${String(m).padStart(2, '0')}:${String(x).padStart(2, '0')}` : `${m}:${String(x).padStart(2, '0')}`; };
const signed = (x, d = 3) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);
const COMPOUND = { S: 'Soft', M: 'Medium', H: 'Hard', I: 'Inter', W: 'Wet', U: '?' };
const smoothstep = x => { x = Math.min(Math.max(x, 0), 1); return x * x * (3 - 2 * x); };
const lerp = (a, b, f) => a + (b - a) * f;

// ---------------------------------------------------------------------------
// Data and the timeline (video seconds <-> race seconds)
// ---------------------------------------------------------------------------
let D, cars, ghost, leaderCar, refCar, N, track, schedule, events;

function median(xs) { const s = xs.slice().sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : 80; }

function prepareCar(c, i, isGhost) {
  const ends = c.lap_ends;
  const pitSet = new Set(c.pit_laps);
  const durs = ends.map((e, k) => e - (k ? ends[k - 1] : 0));
  const normal = median(durs.filter((d, k) => k > 0 && !pitSet.has(k + 1) && !pitSet.has(k)));
  const finished = c.position != null || isGhost;
  return { ...c, idx: i, ghost: isGhost, ends, pitSet, normal, finished, lane: isGhost ? 0 : ((i % 3) - 1) * 2.2 };
}

function buildSchedule() {
  const W = leaderCar.ends;                          // the winner's real lap ends
  const interest = new Set();
  for (const c of [...cars.filter(c => c.position && c.position <= 5), ghost]) for (const p of c.pit_laps) { interest.add(p); interest.add(p + 1); }
  const w = [];
  for (let k = 1; k <= N; k++) w.push(k <= 2 ? 4.5 : k >= N - 1 ? 4 : interest.has(k) ? 2.2 : 1);
  const raceVideo = TOTAL - INTRO - OUTRO;
  const sum = w.reduce((a, b) => a + b, 0);
  const knots = [[0, -INTRO], [INTRO, 0]];          // [video s, race s]
  let v = INTRO;
  for (let k = 0; k < N; k++) { v += raceVideo * w[k] / sum; knots.push([v, W[k]]); }
  const tail = Math.max(...cars.filter(c => c.finished).map(c => c.ends.at(-1)), ghost.ends.at(-1)) + 15;
  knots.push([TOTAL, Math.max(tail, W[N - 1] + 40)]);
  return knots;
}

function raceTimeAt(v) {
  const K = schedule;
  if (v <= K[0][0]) return K[0][1];
  for (let i = 1; i < K.length; i++) {
    if (v <= K[i][0]) { const [v0, t0] = K[i - 1], [v1, t1] = K[i]; return t0 + (t1 - t0) * (v - v0) / (v1 - v0); }
  }
  return K.at(-1)[1];
}
function videoAt(t) {
  const K = schedule;
  for (let i = 1; i < K.length; i++) {
    if (t <= K[i][1]) { const [v0, t0] = K[i - 1], [v1, t1] = K[i]; return v0 + (v1 - v0) * (t - t0) / ((t1 - t0) || 1); }
  }
  return K.at(-1)[0];
}
function speedAt(v) {
  const K = schedule;
  for (let i = 1; i < K.length; i++) if (v <= K[i][0]) return (K[i][1] - K[i - 1][1]) / (K[i][0] - K[i - 1][0]);
  return 1;
}

// ---------------------------------------------------------------------------
// Where is each car? (race distance in laps, pit-lane flag)
// ---------------------------------------------------------------------------
let profile;                // distance fraction at 201 evenly spaced time fractions
function distAtTimeFrac(f) {
  f = Math.min(Math.max(f, 0), 1) * (profile.length - 1);
  const i = Math.floor(f), r = f - i;
  return i >= profile.length - 1 ? 1 : lerp(profile[i], profile[i + 1], r);
}
function timeFracAtDist(d) {                 // inverse of the profile (monotone)
  let lo = 0, hi = profile.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (profile[mid] < d) lo = mid; else hi = mid; }
  const r = (d - profile[lo]) / ((profile[hi] - profile[lo]) || 1);
  return (lo + r) / (profile.length - 1);
}

function pitPosition(c, lapNo, t) {
  // Pit stop at the end of lapNo: from pit entry (lap fraction PIT_IN) to pit exit (PIT_OUT next lap).
  const k = lapNo - 1, ends = c.ends;
  const prevEnd = k ? ends[k - 1] : 0;
  const start = prevEnd + c.normal * timeFracAtDist(PIT_IN);
  const end = (ends[k + 1] ?? ends[k] + c.normal) - c.normal * (1 - timeFracAtDist(PIT_OUT));
  const u = Math.min(Math.max((t - start) / ((end - start) || 1), 0), 1);
  const s = u < 0.42 ? u / 0.42 * 0.5 : u < 0.58 ? 0.5 : 0.5 + (u - 0.58) / 0.42 * 0.5;   // drive in, stop, drive out
  const ramp = smoothstep(Math.min(u, 1 - u) / 0.12);
  return { d: lapNo - 1 + PIT_IN + s * (1 - PIT_IN + PIT_OUT), pit: true, lateral: PIT_SIDE * ramp, stopped: u >= 0.42 && u < 0.58, start, end };
}

function carState(c, t) {
  const ends = c.ends, L = ends.length;
  if (t <= 0) {
    const slot = (c.grid || 20) - 1;
    return { d: -(10 + slot * 8) / track.length, lap: 0, pit: false, lateral: slot % 2 ? -3 : 3, done: false };
  }
  if (t >= ends[L - 1]) {
    const after = t - ends[L - 1];
    if (!c.finished) return { d: L, lap: L, pit: false, lateral: 0, done: true, out: true, hidden: after > 4 };
    return { d: L + Math.min(0.3, after / c.normal * 0.55), lap: L, pit: false, lateral: 0, done: true };
  }
  let k = 0, lo = 0, hi = L - 1;              // first lap whose end is after t
  while (lo < hi) { const mid = (lo + hi) >> 1; if (ends[mid] > t) hi = mid; else lo = mid + 1; }
  k = lo;
  const lapNo = k + 1, prevEnd = k ? ends[k - 1] : 0, dur = ends[k] - prevEnd;
  if (c.pitSet.has(lapNo)) {                                 // in-lap
    const p = pitPosition(c, lapNo, t);
    if (t >= p.start) return { ...p, lap: k };
  } else if (c.pitSet.has(lapNo - 1)) {                      // out-lap
    const p = pitPosition(c, lapNo - 1, t);
    if (t <= p.end) return { ...p, lap: k };
    return { d: k + distAtTimeFrac(1 - (ends[k] - t) / c.normal), lap: k, pit: false, lateral: c.lane };
  }
  if (c.pitSet.has(lapNo)) return { d: k + distAtTimeFrac((t - prevEnd) / c.normal), lap: k, pit: false, lateral: c.lane };
  if (k === 0) {                                             // lap 1 starts from the grid
    const g = (10 + ((c.grid || 20) - 1) * 8) / track.length;
    return { d: -g + (1 + g) * distAtTimeFrac(t / dur), lap: 0, pit: false, lateral: c.lane };
  }
  return { d: k + distAtTimeFrac((t - prevEnd) / dur), lap: k, pit: false, lateral: c.lane };
}

// ---------------------------------------------------------------------------
// The track (smooth 3D curve through the real positions)
// ---------------------------------------------------------------------------
const Pt = new Float32Array(SAMPLES * 3), Tg = new Float32Array(SAMPLES * 3);

function buildTrack() {
  const pts = D.track.points.map(([x, y, z]) => new THREE.Vector3(x, 0, -y));
  const zs = D.track.points.map(p => p[2]);
  const zmin = Math.min(...zs);
  D.track.points.forEach((p, i) => { pts[i].y = (p[2] - zmin) * ELEV; });
  if (pts[0].distanceTo(pts.at(-1)) < 5) pts.pop();
  const curve = new THREE.CatmullRomCurve3(pts, true, 'centripetal');
  const spaced = curve.getSpacedPoints(SAMPLES);
  for (let i = 0; i < SAMPLES; i++) {
    const p = spaced[i], q = spaced[(i + 1) % SAMPLES];
    Pt.set([p.x, p.y, p.z], i * 3);
    const t = new THREE.Vector3().subVectors(q, p).normalize();
    Tg.set([t.x, t.y, t.z], i * 3);
  }
  // smooth the tangents a little
  const sm = new Float32Array(Tg.length);
  for (let i = 0; i < SAMPLES; i++) for (let a = 0; a < 3; a++) {
    let s = 0; for (let j = -6; j <= 6; j++) s += Tg[(((i + j) % SAMPLES + SAMPLES) % SAMPLES) * 3 + a]; sm[i * 3 + a] = s / 13;
  }
  Tg.set(sm);
  let len = 0;
  for (let i = 0; i < SAMPLES; i++) { const j = (i + 1) % SAMPLES; len += Math.hypot(Pt[j * 3] - Pt[i * 3], Pt[j * 3 + 1] - Pt[i * 3 + 1], Pt[j * 3 + 2] - Pt[i * 3 + 2]); }
  return { length: len, center: centerOf() };
}

function centerOf() {
  const b = new THREE.Box3();
  for (let i = 0; i < SAMPLES; i++) b.expandByPoint(new THREE.Vector3(Pt[i * 3], Pt[i * 3 + 1], Pt[i * 3 + 2]));
  return { box: b, mid: b.getCenter(new THREE.Vector3()), size: b.getSize(new THREE.Vector3()) };
}

const _p = new THREE.Vector3(), _t = new THREE.Vector3(), _s = new THREE.Vector3();
function frameAt(frac, out = { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() }) {
  const f = ((frac % 1) + 1) % 1 * SAMPLES, i = Math.floor(f) % SAMPLES, j = (i + 1) % SAMPLES, r = f - Math.floor(f);
  out.pos.set(lerp(Pt[i * 3], Pt[j * 3], r), lerp(Pt[i * 3 + 1], Pt[j * 3 + 1], r), lerp(Pt[i * 3 + 2], Pt[j * 3 + 2], r));
  out.tan.set(lerp(Tg[i * 3], Tg[j * 3], r), lerp(Tg[i * 3 + 1], Tg[j * 3 + 1], r), lerp(Tg[i * 3 + 2], Tg[j * 3 + 2], r)).normalize();
  out.side.set(-out.tan.z, 0, out.tan.x).normalize();
  return out;
}

function ribbon(fromF, toF, offA, offB, y, color, steps) {
  const pos = [], idx = [], f = { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() };
  for (let s = 0; s <= steps; s++) {
    frameAt(lerp(fromF, toF, s / steps), f);
    const offs = typeof offA === 'function' ? [offA(s / steps), offB(s / steps)] : [offA, offB];
    for (const o of offs) pos.push(f.pos.x + f.side.x * o, f.pos.y + y, f.pos.z + f.side.z * o);
    if (s < steps) { const a = s * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.92, metalness: 0, side: THREE.DoubleSide }));
}

function kerbs(scene) {
  // red/white kerbs on both edges wherever the track bends sharply
  const f0 = { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() }, f1 = { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() };
  const pos = [], col = [], idx = [];
  const red = new THREE.Color('#d62b2b'), white = new THREE.Color('#f1f1f1');
  const step = 4 / track.length;
  let n = 0;
  for (let f = 0; f < 1; f += step) {
    frameAt(f - 0.004, f0); frameAt(f + 0.004, f1);
    const bend = f0.tan.angleTo(f1.tan) / (0.008 * track.length);       // rad per m
    if (bend < 0.0035) continue;
    const c = Math.floor(f / step) % 2 ? red : white;
    for (const sideSign of [1, -1]) {
      const a = frameAt(f, { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() }), b = frameAt(f + step, { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() });
      const o1 = sideSign * TRACK_W / 2, o2 = sideSign * (TRACK_W / 2 + 1.6);
      for (const [fr, o] of [[a, o1], [a, o2], [b, o1], [b, o2]]) { pos.push(fr.pos.x + fr.side.x * o, fr.pos.y + 0.06, fr.pos.z + fr.side.z * o); col.push(c.r, c.g, c.b); }
      idx.push(n, n + 1, n + 2, n + 1, n + 3, n + 2); n += 4;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx); g.computeVertexNormals();
  scene.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, side: THREE.DoubleSide })));
}

function terrain() {
  // Ground that follows the track's elevation: each vertex takes an inverse-distance
  // weighted height of nearby track points, and sits just under the road near the track.
  const { box } = track.center, margin = 900;
  const x0 = box.min.x - margin, x1 = box.max.x + margin, z0 = box.min.z - margin, z1 = box.max.z + margin;
  const nx = 240, nz = Math.round(240 * (z1 - z0) / (x1 - x0));
  const S = [];
  for (let i = 0; i < SAMPLES; i += 10) S.push([Pt[i * 3], Pt[i * 3 + 1], Pt[i * 3 + 2]]);
  const meanY = S.reduce((a, p) => a + p[1], 0) / S.length;
  const pos = new Float32Array((nx + 1) * (nz + 1) * 3), col = new Float32Array(pos.length);
  const grass = new THREE.Color('#4f6e3d'), dry = new THREE.Color('#6f7f4a');
  let k = 0;
  for (let j = 0; j <= nz; j++) for (let i = 0; i <= nx; i++) {
    const x = lerp(x0, x1, i / nx), z = lerp(z0, z1, j / nz);
    let wsum = 0, hsum = 0, dmin = Infinity, ynear = meanY;
    for (const [px, py, pz] of S) {
      const d2 = (x - px) ** 2 + (z - pz) ** 2;
      if (d2 < dmin) { dmin = d2; ynear = py; }
      const w = 1 / Math.pow(d2 + 2500, 1.5);
      wsum += w; hsum += w * py;
    }
    dmin = Math.sqrt(dmin);
    const idw = lerp(hsum / wsum, meanY, smoothstep((dmin - 300) / 600));
    const y = lerp(ynear - 1.4, idw - 0.9, smoothstep((dmin - 40) / 120));
    pos.set([x, y, z], k * 3);
    const c = grass.clone().lerp(dry, 0.5 + 0.5 * Math.sin(x * 0.004) * Math.cos(z * 0.005));
    col.set([c.r, c.g, c.b], k * 3);
    k++;
  }
  const idx = [];
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    const a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1;
    idx.push(a, c, b, b, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setIndex(idx); g.computeVertexNormals();
  return new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1 }));
}

function chequered() {
  const c = document.createElement('canvas'); c.width = 256; c.height = 64;
  const x = c.getContext('2d');
  for (let i = 0; i < 16; i++) for (let j = 0; j < 4; j++) { x.fillStyle = (i + j) % 2 ? '#111' : '#f4f4f4'; x.fillRect(i * 16, j * 16, 16, 16); }
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function skyTexture() {
  const c = document.createElement('canvas'); c.width = 4; c.height = 256;
  const x = c.getContext('2d'), g = x.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0, '#5b7fb3'); g.addColorStop(0.55, '#a9bfd8'); g.addColorStop(1, '#e8dcc6');
  x.fillStyle = g; x.fillRect(0, 0, 4, 256);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function buildScene(scene) {
  scene.background = skyTexture();
  scene.fog = new THREE.Fog('#cfc8b8', 2500, 9000);
  scene.add(new THREE.HemisphereLight('#dbe6ff', '#4a5a3a', 1.1));
  const sun = new THREE.DirectionalLight('#fff1dc', 2.2); sun.position.set(-1500, 2200, 900); scene.add(sun);

  scene.add(terrain());
  const steps = 2400;
  scene.add(ribbon(0, 1, TRACK_W / 2 + 9, -TRACK_W / 2 - 9, -0.08, '#8f9a7a', steps));   // run-off
  scene.add(ribbon(0, 1, TRACK_W / 2, -TRACK_W / 2, 0, '#3d4046', steps));               // asphalt
  for (const o of [TRACK_W / 2 - 0.4, -TRACK_W / 2 + 0.4]) scene.add(ribbon(0, 1, o + 0.25, o - 0.25, 0.03, '#f2f2f2', steps));
  kerbs(scene);
  // pit lane beside the main straight
  const pitOff = s => PIT_SIDE * smoothstep(Math.min(s, 1 - s) / 0.12);
  scene.add(ribbon(PIT_IN - 1, PIT_OUT, s => pitOff(s) + 5, s => pitOff(s) - 5, -0.02, '#4a4d54', 300));
  // start/finish line and gantry
  const f = frameAt(0);
  const line = new THREE.Mesh(new THREE.PlaneGeometry(TRACK_W, 2.4), new THREE.MeshBasicMaterial({ map: chequered() }));
  line.position.copy(f.pos).add(new THREE.Vector3(0, 0.07, 0));
  line.lookAt(f.pos.clone().add(new THREE.Vector3(0, 10, 0)));
  line.rotateZ(Math.atan2(f.tan.x, f.tan.z));
  scene.add(line);
  const gantryMat = new THREE.MeshStandardMaterial({ color: '#1d1f24', metalness: 0.4, roughness: 0.5 });
  const gantry = new THREE.Group();
  for (const o of [TRACK_W / 2 + 2, -TRACK_W / 2 - 2]) { const post = new THREE.Mesh(new THREE.BoxGeometry(0.8, 9, 0.8), gantryMat); post.position.set(o, 4.5, 0); gantry.add(post); }
  const beam = new THREE.Mesh(new THREE.BoxGeometry(TRACK_W + 5, 1.6, 0.9), gantryMat); beam.position.set(0, 8.6, 0); gantry.add(beam);
  const lightsGroup = new THREE.Group();
  for (let i = 0; i < 5; i++) { const l = new THREE.Mesh(new THREE.SphereGeometry(0.45, 12, 8), new THREE.MeshBasicMaterial({ color: '#330606' })); l.position.set(-3 + i * 1.5, 8.6, 0.5); lightsGroup.add(l); }
  gantry.add(lightsGroup);
  gantry.position.copy(f.pos);
  gantry.rotation.y = Math.atan2(f.tan.x, f.tan.z);
  scene.add(gantry);
  return lightsGroup;
}

// ---------------------------------------------------------------------------
// Cars
// ---------------------------------------------------------------------------
function makeCar(color, isGhost) {
  const g = new THREE.Group();
  const body = isGhost
    ? new THREE.MeshStandardMaterial({ color: '#2ee67a', emissive: '#2ee67a', emissiveIntensity: 0.9, transparent: true, opacity: 0.62, depthWrite: false })
    : new THREE.MeshStandardMaterial({ color, metalness: 0.35, roughness: 0.42 });
  const dark = isGhost ? body : new THREE.MeshStandardMaterial({ color: '#15171b', roughness: 0.6 });
  const tyre = isGhost ? body : new THREE.MeshStandardMaterial({ color: '#0b0b0c', roughness: 0.9 });
  const add = (geo, mat, x, y, z) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); g.add(m); return m; };
  add(new THREE.BoxGeometry(0.9, 0.42, 3.6), body, 0, 0.42, 0);          // chassis
  add(new THREE.BoxGeometry(0.42, 0.28, 1.5), body, 0, 0.36, 2.5);       // nose
  add(new THREE.BoxGeometry(1.55, 0.38, 1.5), body, 0, 0.38, -0.3);      // sidepods
  add(new THREE.BoxGeometry(1.9, 0.08, 0.45), dark, 0, 0.16, 3.15);      // front wing
  add(new THREE.BoxGeometry(1.5, 0.4, 0.14), dark, 0, 0.92, -2.05);      // rear wing
  add(new THREE.BoxGeometry(0.1, 0.5, 0.1), dark, 0, 0.66, -1.95);       // wing post
  add(new THREE.BoxGeometry(0.5, 0.32, 0.7), dark, 0, 0.7, 0.35);        // cockpit / halo
  const wheel = new THREE.CylinderGeometry(0.36, 0.36, 0.36, 14); wheel.rotateZ(Math.PI / 2);
  for (const [x, z] of [[0.92, 1.55], [-0.92, 1.55], [0.95, -1.45], [-0.95, -1.45]]) add(wheel, tyre, x, 0.36, z);
  if (!isGhost) {                                                       // soft shadow blob
    const sh = new THREE.Mesh(new THREE.CircleGeometry(1.6, 20), new THREE.MeshBasicMaterial({ color: '#000', transparent: true, opacity: 0.28, depthWrite: false }));
    sh.rotation.x = -Math.PI / 2; sh.scale.set(0.8, 1.9, 1); sh.position.y = 0.04; g.add(sh);
  }
  g.scale.setScalar(CAR_SCALE);
  return g;
}

// ---------------------------------------------------------------------------
// Events (banners)
// ---------------------------------------------------------------------------
function buildEvents() {
  const ev = [{ t: 0, tag: 'Lights out', text: `${D.race.event} · ${N} laps` }];
  const watch = [...cars.filter(c => c.position && c.position <= 5)];
  for (const c of [...watch, ghost]) {
    for (const lap of c.pit_laps) {
      const from = COMPOUND[c.compounds[lap - 1]] || '?', to = COMPOUND[c.compounds[lap]] || '?';
      ev.push({ t: c.ends[lap - 1], tag: c.ghost ? 'GA ghost pits' : 'Pit stop', text: `${c.ghost ? 'GA plan' : c.code} · ${from} → ${to} · lap ${lap}`, ghost: c.ghost });
    }
  }
  ev.push({ t: leaderCar.ends[N - 2], tag: 'Final lap', text: `${leaderCar.code} leads` });
  ev.push({ t: leaderCar.ends[N - 1], tag: 'Chequered flag', text: `${leaderCar.name} wins the ${D.race.event}` });
  const delta = ghost.ends.at(-1) - refCar.ends.at(-1);
  ev.push({ t: ghost.ends.at(-1), tag: 'GA ghost finishes', text: `${Math.abs(delta).toFixed(1)} s ${delta < 0 ? 'ahead of' : 'behind'} ${refCar.code}'s real race`, ghost: true });
  return ev.sort((a, b) => a.t - b.t).map(e => ({ ...e, v: videoAt(e.t) }));
}

// ---------------------------------------------------------------------------
// Camera director
// ---------------------------------------------------------------------------
const SHOT = 7;
function directorShot(v, t, states) {
  if (v < INTRO) return { type: 'grid' };
  if (t > leaderCar.ends[N - 1] + 2) return { type: 'overview' };
  const gs = states.get(ghost);
  if (gs.pit) return { type: 'chase', car: ghost };
  if (t > leaderCar.ends[N - 3]) return { type: Math.floor(v / SHOT) % 2 ? 'chase' : 'heli', car: Math.floor(v / SHOT) % 2 ? ghost : leader(states) };
  const fast = speedAt(v) > 12;
  const i = Math.floor((v - INTRO) / SHOT);
  const cycle = fast
    ? [{ type: 'drone', car: ghost }, { type: 'overview' }, { type: 'drone', car: 'leader' }, { type: 'drone', car: ghost }]
    : [{ type: 'chase', car: ghost }, { type: 'heli', car: 'leader' }, { type: 'drone', car: ghost }, { type: 'chase', car: 'leader' }];
  const s = cycle[i % cycle.length];
  return { ...s, car: s.car === 'leader' ? leader(states) : s.car };
}

function leader(states) {
  let best = null, bd = -Infinity;
  for (const c of cars) { const s = states.get(c); if (!s.hidden && s.d > bd) { bd = s.d; best = c; } }
  return best;
}

const camTmp = { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() };
function placeCamera(camera, shot, v, states) {
  const { mid, size } = track.center;
  const span = Math.max(size.x, size.z);
  if (shot.type === 'grid') {
    const f = frameAt(-0.012);
    const a = 0.6 + v * 0.05;
    camera.position.set(f.pos.x + Math.cos(a) * 120, f.pos.y + 45, f.pos.z + Math.sin(a) * 120);
    camera.lookAt(f.pos.x, f.pos.y, f.pos.z);
    camera.fov = 50;
  } else if (shot.type === 'overview') {
    const a = 0.8 + v * 0.03;
    camera.position.set(mid.x + Math.cos(a) * span * 0.75, span * 0.62, mid.z + Math.sin(a) * span * 0.75);
    camera.lookAt(mid.x, 0, mid.z);
    camera.fov = 42;
  } else {
    const s = states.get(shot.car);
    frameAt(s.d, camTmp);
    const p = camTmp.pos.clone().addScaledVector(camTmp.side, s.lateral || 0);
    // heading averaged over a stretch of track, so the camera does not whip round corners
    const ahead = frameAt(s.d + 0.006, { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() }).pos;
    const behind = frameAt(s.d - 0.006, { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() }).pos;
    const fwd = ahead.sub(behind).setY(0).normalize();
    if (shot.type === 'chase') {
      camera.position.copy(p).addScaledVector(fwd, -26).add(new THREE.Vector3(0, 9, 0));
      camera.lookAt(p.clone().addScaledVector(fwd, 30).add(new THREE.Vector3(0, 2, 0)));
      camera.fov = 55;
    } else if (shot.type === 'heli') {
      const sideV = new THREE.Vector3(-fwd.z, 0, fwd.x);
      camera.position.copy(p).addScaledVector(fwd, -70).addScaledVector(sideV, 45).add(new THREE.Vector3(0, 55, 0));
      camera.lookAt(p.clone().addScaledVector(fwd, 25));
      camera.fov = 45;
    } else {                                                         // drone: fixed world offset
      camera.position.copy(p).add(new THREE.Vector3(-170, 210, 170));
      camera.lookAt(p);
      camera.fov = 40;
    }
  }
  camera.updateProjectionMatrix();
}

// ---------------------------------------------------------------------------
// Overlay
// ---------------------------------------------------------------------------
const rowEls = new Map();
function lapsDone(c, t) { let n = 0; while (n < c.ends.length && c.ends[n] <= t) n++; return n; }

// Live gap: how long ago the leader was where this car is now (binary search on the
// leader's distance, which only ever increases). Always grows down the order, and a pit
// stop's cost shows up at once, like a broadcast timing tower updated between lines.
function liveGap(lead, d, t) {
  let lo = 0, hi = t;
  for (let i = 0; i < 32; i++) {
    const mid = (lo + hi) / 2;
    if (carState(lead, mid).d < d) lo = mid; else hi = mid;
  }
  return t - hi;
}

function updateOverlay(v, t, states) {
  const all = [...cars, ghost];
  const lead = leader(states);
  const order = all.filter(c => !states.get(c).hidden || !c.finished)
    .sort((a, b) => {
      const sa = states.get(a), sb = states.get(b);
      if (!!sa.out !== !!sb.out) return sa.out ? 1 : -1;
      if (t <= 0) return (a.grid || 99) - (b.grid || 99) || (a.ghost ? 1 : -1);
      return sb.d - sa.d;
    });
  const leadDone = lead ? lapsDone(lead, t) : 0;
  const lapNow = Math.min(N, Math.max(1, leadDone + 1));
  $('towerLap').textContent = t <= 0 ? 'GRID' : (leadDone >= N ? 'FINISH' : `LAP ${lapNow}/${N}`);
  $('lapChip').textContent = t <= 0 ? `0/${N}` : `${Math.min(lapNow, N)}/${N}`;
  $('timeChip').textContent = fmtClock(t);
  const sp = speedAt(v);
  $('speedChip').textContent = v < INTRO ? 'LIVE' : `×${Math.round(sp)}`;

  const rows = $('towerRows');
  const visible = order.slice(0, 21);
  rows.style.height = `${visible.length * 1.72}em`;
  visible.forEach((c, i) => {
    let el = rowEls.get(c);
    if (!el) {
      el = document.createElement('div');
      el.className = `trow${c.ghost ? ' ghost' : ''}`;
      el.innerHTML = `<span class="p"></span><span class="bar" style="background:${c.ghost ? 'var(--green)' : c.color}"></span><span class="code">${c.code}</span><span class="gap"></span><span class="tyre"></span>`;
      rows.appendChild(el);
      rowEls.set(c, el);
    }
    el.style.display = '';
    el.style.transform = `translateY(${i * 1.72}em)`;
    const s = states.get(c);
    el.querySelector('.p').textContent = c.ghost ? 'GA' : String(order.filter(x => !x.ghost).indexOf(c) + 1);
    const done = lapsDone(c, t);
    let gap = '';
    if (s.out) gap = '<span class="out">OUT</span>';
    else if (s.pit) gap = '<span class="pit">PIT</span>';
    else if (t <= 0) gap = c.ghost ? `grid P${c.grid}` : '';
    else if (c === lead) gap = 'Leader';
    else if (done >= 1 && lead) {
      // lapped = a full lap's distance behind the leader (not merely the other side of the line)
      const leadD = states.get(lead).d;
      const lapsDown = Math.floor(leadD - s.d + 1e-9);
      // the ghost can be ahead of the real leader: then show how far ahead (negative)
      gap = lapsDown >= 1 ? `+${lapsDown} LAP` : s.d > leadD ? signed(-liveGap(c, leadD, t), 3) : signed(liveGap(lead, s.d, t), 3);
    }
    el.querySelector('.gap').innerHTML = gap;
    const cmp = c.compounds[Math.min(Math.max(s.lap, 0), c.compounds.length - 1)] || 'U';
    const ty = el.querySelector('.tyre');
    ty.className = `tyre ${cmp}`; ty.textContent = cmp;
  });
  for (const [c, el] of rowEls) if (!visible.includes(c)) el.style.display = 'none';

  // GA ghost vs the reference driver's real race, at the last line both crossed
  const common = Math.min(lapsDone(ghost, t), lapsDone(refCar, t));
  $('versusHead').textContent = `GA ghost vs ${refCar.code} (real)`;
  if (common >= 1) {
    const dlt = ghost.ends[common - 1] - refCar.ends[common - 1];
    $('versusDelta').textContent = `${signed(dlt, 2)} s`;
    $('versusDelta').style.color = dlt <= 0 ? 'var(--green)' : 'var(--ink)';
    $('versusLbl').textContent = dlt <= 0 ? `ahead after lap ${common}` : `behind after lap ${common}`;
  } else { $('versusDelta').textContent = '—'; $('versusLbl').textContent = 'same car, same grid slot'; }
  let virtualPos;
  if (t >= ghost.ends.at(-1)) {            // finished: compare finishing times
    virtualPos = 1 + cars.filter(x => x.finished && x.ends.length === N && x.ends.at(-1) < ghost.ends.at(-1)).length;
    $('versusPos').textContent = `would finish P${virtualPos}`;
  } else {
    const realOrder = order.filter(x => !x.ghost && !states.get(x).out);
    const i = realOrder.findIndex(x => states.get(x).d < states.get(ghost).d);
    virtualPos = i < 0 ? realOrder.length + 1 : i + 1;
    $('versusPos').textContent = t > 0 ? `would run P${virtualPos}` : '';
  }
  $('versusPlan').textContent = `GA: ${ghost.plan.replaceAll('->', '→')} · ${refCar.code}: ${refCar.plan}`;

  // banner: the most recent event, for 3 s of video
  const recent = events.filter(e => e.v <= v && v < e.v + 3.2).at(-1);
  const b = $('banner');
  if (recent && v >= INTRO - 0.01) {
    b.className = `banner show${recent.ghost ? ' ghost' : ''}`;
    $('bannerTag').textContent = recent.tag; $('bannerTxt').textContent = recent.text;
  } else b.className = 'banner';

  // title card, start lights, results
  $('titleCard').classList.toggle('show', v < INTRO - 0.2);
  const lightsOn = v < INTRO ? Math.min(5, Math.max(0, Math.floor((v - (INTRO - 3.4)) / 0.55) + 1)) : 0;
  document.querySelectorAll('#lights .light').forEach((l, i) => l.classList.toggle('on', i < lightsOn));
  gantryLights.children.forEach((l, i) => l.material.color.set(i < lightsOn ? '#ff2a1a' : '#330606'));
  $('resultCard').classList.toggle('show', v > TOTAL - 5);
}

function buildResults() {
  const fin = cars.filter(c => c.position).sort((a, b) => a.position - b.position);
  const rows = fin.slice(0, 10).map(c => ({ code: c.code, color: c.color, time: c.lap_ends.length === N ? c.ends.at(-1) : null, status: c.status }));
  const gTime = ghost.ends.at(-1);
  let at = rows.findIndex(r => r.time != null && gTime < r.time);
  if (at < 0) at = rows.length;
  rows.splice(at, 0, { code: 'GA ghost', color: 'var(--green)', time: gTime, ghost: true });
  const win = fin[0].ends.at(-1);
  $('results').innerHTML = `<div class="rh">Classification · ${D.race.event}</div>` + rows.map((r, i) => `
    <div class="rr${r.ghost ? ' ghost' : ''}"><span>${r.ghost ? 'GA' : `P${i + 1 - (at <= i ? 1 : 0)}`}</span><span style="background:${r.color};height:1.1em"></span>
    <span>${r.code}</span><span class="t">${r.time == null ? r.status : r.time === win ? fmtClock(win) + '.' + String(Math.round((win % 1) * 1000)).padStart(3, '0') : signed(r.time - win, 3)}</span></div>`).join('')
    + `<div class="note">The GA ghost drives ${refCar.code}'s car with the GA's plan; its lap times come from the calibrated simulation. The model replays the real race within a few seconds, so read small gaps with care.</div>`;
}

// ---------------------------------------------------------------------------
// Labels over the cars
// ---------------------------------------------------------------------------
const labelEls = new Map();
const _v = new THREE.Vector3();
function updateLabels(camera, states, w, h) {
  // name tags never sit on top of the broadcast panels
  const stageBox = $('stage').getBoundingClientRect();
  const panels = ['tower', 'versus', 'banner'].map(id => $(id).getBoundingClientRect())
    .concat([document.querySelector('.topright').getBoundingClientRect(), document.querySelector('.brand').getBoundingClientRect()])
    .map(r => ({ l: r.left - stageBox.left - 40, r: r.right - stageBox.left + 40, t: r.top - stageBox.top - 8, b: r.bottom - stageBox.top + 24 }));
  for (const [c, mesh] of carMeshes) {
    let el = labelEls.get(c);
    if (!el) {
      el = document.createElement('div');
      el.className = `carlabel${c.ghost ? ' ghost' : ''}`;
      el.style.borderColor = c.ghost ? '' : c.color;
      el.textContent = c.ghost ? 'GA GHOST' : c.code;
      $('labels').appendChild(el);
      labelEls.set(c, el);
    }
    const s = states.get(c);
    _v.copy(mesh.position).add(new THREE.Vector3(0, 4.5 * CAR_SCALE, 0));
    const dist = camera.position.distanceTo(mesh.position);
    _v.project(camera);
    const x = (_v.x + 1) / 2 * w, y = (1 - _v.y) / 2 * h;
    const covered = panels.some(p => x > p.l && x < p.r && y > p.t && y < p.b);
    const show = mesh.visible && _v.z < 1 && x > 20 && x < w - 20 && y > 24 && y < h - 10
      && (c.ghost || dist < 900) && !s.hidden && !covered;
    el.style.display = show ? '' : 'none';
    if (show) { el.style.left = `${x}px`; el.style.top = `${y}px`; }
  }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
let renderer, scene, camera, controls, carMeshes, gantryLights, trail;

function statesAt(t) {
  const m = new Map();
  for (const c of [...cars, ghost]) m.set(c, carState(c, t));
  return m;
}

const tmpF = { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() };
function renderAt(v, camMode = 'auto') {
  v = Math.min(Math.max(v, 0), TOTAL);
  const t = raceTimeAt(v);
  const states = statesAt(t);
  for (const [c, mesh] of carMeshes) {
    const s = states.get(c);
    mesh.visible = !s.hidden;
    frameAt(s.d, tmpF);
    mesh.position.copy(tmpF.pos).addScaledVector(tmpF.side, s.lateral || 0);
    mesh.position.y += 0.05;
    const look = frameAt(s.d + 0.002, { pos: new THREE.Vector3(), tan: new THREE.Vector3(), side: new THREE.Vector3() }).pos.addScaledVector(tmpF.side, s.lateral || 0);
    look.y = mesh.position.y;
    mesh.lookAt(look);
  }
  // ghost light trail: where the ghost was over the last few race seconds.
  // The buffer is allocated once and updated in place (a new buffer per frame leaks GPU memory).
  const arr = trail.geometry.attributes.position.array;
  for (let i = 0; i < TRAIL; i++) {
    const s = carState(ghost, t - i * 0.35);
    frameAt(s.d, tmpF);
    arr[i * 3] = tmpF.pos.x + tmpF.side.x * (s.lateral || 0);
    arr[i * 3 + 1] = tmpF.pos.y + 1.2;
    arr[i * 3 + 2] = tmpF.pos.z + tmpF.side.z * (s.lateral || 0);
  }
  trail.geometry.attributes.position.needsUpdate = true;
  trail.geometry.computeBoundingSphere();
  trail.visible = t > 0;

  if (camMode === 'ghost') placeCamera(camera, { type: speedAt(v) > 12 ? 'drone' : 'chase', car: ghost }, v, states);
  else if (camMode === 'leader') placeCamera(camera, { type: speedAt(v) > 12 ? 'drone' : 'heli', car: leader(states) }, v, states);
  else if (camMode === 'auto') placeCamera(camera, directorShot(v, t, states), v, states);
  updateOverlay(v, t, states);
  camera.updateMatrixWorld();      // labels are projected before render(), which would otherwise use last frame's camera
  const size = renderer.getSize(new THREE.Vector2());
  updateLabels(camera, states, size.x, size.y);
  renderer.render(scene, camera);
}

async function init() {
  if (RECORD) document.body.classList.add('record');
  const res = await fetch(`data/${RACE_ID}.json`);
  if (!res.ok) throw new Error(`could not load data/${RACE_ID}.json`);
  D = await res.json();
  N = D.race.laps;
  profile = D.track.profile;
  cars = D.cars.map((c, i) => prepareCar(c, i, false));
  ghost = prepareCar({ ...D.ghost, grid: D.cars.find(c => c.code === D.race.reference).grid, color: '#2ee67a', position: 0 }, 99, true);
  leaderCar = cars.find(c => c.position === 1);
  refCar = cars.find(c => c.code === D.race.reference);
  track = buildTrack();
  schedule = buildSchedule();
  events = buildEvents();

  const stage = $('stage');
  renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: RECORD });
  renderer.setPixelRatio(RECORD ? 1 : Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  stage.prepend(renderer.domElement);
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(45, 16 / 9, 1, 30000);
  gantryLights = buildScene(scene);
  carMeshes = new Map([...cars, ghost].map(c => { const m = makeCar(c.color, c.ghost); scene.add(m); return [c, m]; }));
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
  trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: '#2ee67a', transparent: true, opacity: 0.85 }));
  scene.add(trail);

  $('raceName').textContent = `· ${D.race.event} ${D.race.year}`;
  $('titleH').innerHTML = `${D.race.event.replace('Grand Prix', '<em>Grand Prix</em>')}`;
  $('titleP').textContent = `${D.race.year} · ${N} laps · real race replay`;
  $('titleQ').textContent = `+ GA ghost: ${D.race.reference_name}'s car with the GA's plan`;
  buildResults();
  $('loading').remove();

  const resize = () => {
    const w = RECORD ? 1280 : stage.clientWidth, h = RECORD ? 720 : stage.clientHeight;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = `${w}px`; renderer.domElement.style.height = `${h}px`;
    camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  resize();
  window.addEventListener('resize', resize);
  await document.fonts.ready;

  window.REPLAY = { duration: TOTAL, renderAt: v => renderAt(v, 'auto'), videoAt, ghostPitLaps: ghost.pit_laps,
                    ghostLapEnd: lap => ghost.ends[lap - 1], ready: true };
  if (RECORD) { renderAt(0); return; }
  interactive();
}

function interactive() {
  const sel = $('raceSel');
  sel.innerHTML = Object.entries(RACES).map(([id, name]) => `<option value="${id}" ${id === RACE_ID ? 'selected' : ''}>${name}</option>`).join('');
  sel.addEventListener('change', () => { location.search = `?race=${sel.value}`; });
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enabled = false;
  let v = 0, playing = true, last = performance.now(), camMode = 'auto';
  $('playBtn').addEventListener('click', () => { playing = !playing; $('playBtn').textContent = playing ? 'Pause' : 'Play'; });
  $('scrub').addEventListener('input', e => { v = e.target.value / 1000 * TOTAL; });
  $('camSel').addEventListener('change', e => {
    camMode = e.target.value;
    controls.enabled = camMode === 'free';
    if (controls.enabled) { const { mid } = track.center; controls.target.set(mid.x, 0, mid.z); controls.update(); }
  });
  const loop = now => {
    const dt = (now - last) / 1000; last = now;
    if (playing) { v += dt; if (v > TOTAL) v = 0; }
    $('scrub').value = Math.round(v / TOTAL * 1000);
    $('vtime').textContent = `${fmtClock(v)} / ${fmtClock(TOTAL)}`;
    renderAt(v, camMode);
    if (camMode === 'free') controls.update();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

init().catch(err => {
  const el = $('loading');
  if (el) el.textContent = `Could not load the replay: ${err.message}`;
  window.REPLAY = { error: String(err) };
  console.error(err);
});
