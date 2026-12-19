{
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches, S = 10;    // 1 table unit = 10 scene units
const cv = document.getElementById('scene');
const R3 = new THREE.WebGLRenderer({canvas: cv, antialias: true}); R3.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x06100c);
const cam = new THREE.PerspectiveCamera(42, 1, 0.1, 500);
scene.add(new THREE.AmbientLight(0xbfd8c8, 0.55)); const L1 = new THREE.SpotLight(0xfff3dd, 1.2, 0, 0.7, 0.5); L1.position.set(0, 60, 10); scene.add(L1);
const L2 = new THREE.PointLight(0x58b7ff, 0.35); L2.position.set(-40, 20, -30); scene.add(L2);
// table
function stadium(r0, ext) { const s = new THREE.Shape(); s.moveTo(-S, -S * r0); s.lineTo(S, -S * r0); s.absarc(S, 0, S * r0, -Math.PI / 2, Math.PI / 2, false); s.lineTo(-S, S * r0); s.absarc(-S, 0, S * r0, Math.PI / 2, 3 * Math.PI / 2, false); return s }
let tshape = 'stadium';
function rectS(pad) { const s = new THREE.Shape(), a = S * (2 + pad), b = S * (1 + pad); s.moveTo(-a, -b); s.lineTo(a, -b); s.lineTo(a, b); s.lineTo(-a, b); s.lineTo(-a, -b); return s }
const outline = pad => tshape === 'rect' ? rectS(pad) : stadium(1 + pad);
const feltGeo = () => new THREE.ShapeGeometry(outline(0), 64);
function rimGeo() { const r = outline(0.16); r.holes.push(outline(0)); return new THREE.ExtrudeGeometry(r, {depth: 1.6, bevelEnabled: true, bevelSize: 0.3, bevelThickness: 0.3, curveSegments: 64}) }
const baseGeo = () => new THREE.ExtrudeGeometry(outline(0.16), {depth: 4, bevelEnabled: false, curveSegments: 64});
const felt = new THREE.Mesh(feltGeo(), new THREE.MeshPhongMaterial({color: 0x17643f, shininess: 8}));
felt.rotation.x = -Math.PI / 2; scene.add(felt);
const rim = new THREE.Mesh(rimGeo(), new THREE.MeshPhongMaterial({color: 0x7a4a26, shininess: 40}));
rim.rotation.x = -Math.PI / 2; rim.position.y = -0.2; scene.add(rim);
const base = new THREE.Mesh(baseGeo(), new THREE.MeshPhongMaterial({color: 0x3b2413}));
function rebuildTable() { [felt, rim, base].forEach(m => m.geometry.dispose()); felt.geometry = feltGeo(); rim.geometry = rimGeo(); base.geometry = baseGeo() }
base.rotation.x = Math.PI / 2; base.position.y = -0.05; scene.add(base);
// physics in table units: x in [-2,2], y in [-1,1]
let magnet = false; const WC = 2.2;   // cyclotron frequency when the magnet is on
let onB = null;
function step(p, v, dt, id) {
  if (magnet) { const c = Math.cos(WC * dt), s = Math.sin(WC * dt), vx = v[0]; v[0] = c * vx - s * v[1]; v[1] = s * vx + c * v[1] }
  p[0] += v[0] * dt; p[1] += v[1] * dt;
  if (tshape === 'rect') {
    if (Math.abs(p[0]) > 2) { const vi = [v[0], v[1]], sx = Math.sign(p[0]); p[0] = sx * (4 - Math.abs(p[0])); v[0] = -v[0]; onB && id !== -3 && onB(id, [sx * 2, p[1]], [-sx, 0], vi, v) }
    if (Math.abs(p[1]) > 1) { const vi = [v[0], v[1]], sy = Math.sign(p[1]); p[1] = sy * (2 - Math.abs(p[1])); v[1] = -v[1]; onB && id !== -3 && onB(id, [p[0], sy], [0, -sy], vi, v) }
    return;
  }
  if (Math.abs(p[0]) <= 1) { if (Math.abs(p[1]) > 1) { const vi = [v[0], v[1]]; p[1] = Math.sign(p[1]) * (2 - Math.abs(p[1])); v[1] = -v[1]; onB && id !== -3 && onB(id, [p[0], Math.sign(p[1])], [0, -Math.sign(p[1])], vi, v) } }
  else { const cx = Math.sign(p[0]), dx = p[0] - cx, dy = p[1], d = Math.hypot(dx, dy);
    if (d > 1) { const nx = dx / d, ny = dy / d, dot = v[0] * nx + v[1] * ny, vi = [v[0], v[1]]; v[0] -= 2 * dot * nx; v[1] -= 2 * dot * ny; p[0] = cx + nx * (2 - d); p[1] = ny * (2 - d); onB && id !== -3 && onB(id, [cx + nx, ny], [-nx, -ny], vi, v) } }
}
const toW = (p, y = 0.45) => new THREE.Vector3(p[0] * S, y, -p[1] * S);
// view 0: one ball + trail
const ball = new THREE.Mesh(new THREE.SphereGeometry(0.42, 24, 24), new THREE.MeshPhongMaterial({color: 0xf4efe2, shininess: 90})); scene.add(ball);
const TN = 5000, trailPos = new Float32Array(TN * 3), trailCol = new Float32Array(TN * 3);
const trailG = new THREE.BufferGeometry(); trailG.setAttribute('position', new THREE.BufferAttribute(trailPos, 3)); trailG.setAttribute('color', new THREE.BufferAttribute(trailCol, 3));
const trail = new THREE.Line(trailG, new THREE.LineBasicMaterial({vertexColors: true, transparent: true, opacity: 0.9})); scene.add(trail);
let bp, bv, tr = [];
// view 1: one particle per zero
const NZ = D.zeros.length, zp = [], zv = [];
const zG = new THREE.BufferGeometry(), zPos = new Float32Array(NZ * 3), zCol = new Float32Array(NZ * 3);
zG.setAttribute('position', new THREE.BufferAttribute(zPos, 3)); zG.setAttribute('color', new THREE.BufferAttribute(zCol, 3));
const zPts = new THREE.Points(zG, new THREE.PointsMaterial({size: 0.75, vertexColors: true, transparent: true, opacity: 0.95, depthWrite: false})); scene.add(zPts);
const ghostN = 40, gPos = new Float32Array(NZ * ghostN * 3), gCol = new Float32Array(NZ * ghostN * 3);
const gG = new THREE.BufferGeometry(); gG.setAttribute('position', new THREE.BufferAttribute(gPos, 3)); gG.setAttribute('color', new THREE.BufferAttribute(gCol, 3));
const ghosts = new THREE.Points(gG, new THREE.PointsMaterial({size: 0.28, vertexColors: true, transparent: true, opacity: 0.55, depthWrite: false})); scene.add(ghosts);
const zc = i => { const c = new THREE.Color(); c.setHSL(0.02 + 0.55 * i / NZ, 0.85, 0.62); return c };
// view 2: vibrating table
const GX = D.GX, GY = D.GY; const memG = new THREE.BufferGeometry(); const mPos = new Float32Array(GX * GY * 3), mCol = new Float32Array(GX * GY * 3), idxs = [];
const inT = (x, y) => (Math.abs(x) <= 1 && Math.abs(y) < 1) || ((Math.abs(x) - 1) ** 2 + y * y < 1);
for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) { const x = -2 + 4 * i / (GX - 1), y = -1 + 2 * j / (GY - 1), k = j * GX + i; mPos[3 * k] = x * S; mPos[3 * k + 2] = -y * S }
for (let j = 0; j < GY - 1; j++) for (let i = 0; i < GX - 1; i++) { const a = j * GX + i, b = a + 1, c = a + GX, d = c + 1;
  const ok = k => inT(-2 + 4 * (k % GX) / (GX - 1), -1 + 2 * Math.floor(k / GX) / (GY - 1)) || true;
  const ins = [a, b, c, d].map(k => inT(-2 + 4 * (k % GX) / (GX - 1), -1 + 2 * Math.floor(k / GX) / (GY - 1)));
  if (ins[0] || ins[1] || ins[2]) idxs.push(a, b, c); if (ins[1] || ins[2] || ins[3]) idxs.push(b, d, c) }
memG.setIndex(idxs); memG.setAttribute('position', new THREE.BufferAttribute(mPos, 3)); memG.setAttribute('color', new THREE.BufferAttribute(mCol, 3));
const mem = new THREE.Mesh(memG, new THREE.MeshPhongMaterial({vertexColors: true, side: THREE.DoubleSide, shininess: 30, transparent: true, opacity: 0.95})); scene.add(mem);
let mode = 2;

// ---------- layer: every bounce and angle ----------
let marks = false; const MN = 8000, mkPos = new Float32Array(MN * 3), mkCol = new Float32Array(MN * 3); let mk = 0, mkN = 0;
const mkG = new THREE.BufferGeometry(); mkG.setAttribute('position', new THREE.BufferAttribute(mkPos, 3)); mkG.setAttribute('color', new THREE.BufferAttribute(mkCol, 3));
const mkPts = new THREE.Points(mkG, new THREE.PointsMaterial({size: 0.55, vertexColors: true, transparent: true, opacity: 0.9, depthWrite: false})); scene.add(mkPts); mkPts.visible = false;
const FN = 14, fanPos = new Float32Array(FN * 4 * 3), fanG = new THREE.BufferGeometry(); fanG.setAttribute('position', new THREE.BufferAttribute(fanPos, 3));
const fans = new THREE.LineSegments(fanG, new THREE.LineBasicMaterial({color: 0xffe08a})); scene.add(fans); fans.visible = false;
const CN = 6000, cPos = new Float32Array(CN * 3), cG = new THREE.BufferGeometry(); cG.setAttribute('position', new THREE.BufferAttribute(cPos, 3));
const curves = new THREE.Points(cG, new THREE.PointsMaterial({size: 0.18, color: 0xffb347, transparent: true, opacity: 0.55, depthWrite: false})); scene.add(curves); curves.visible = false; let ck = 0;
const bins = new Array(18).fill(0); let nb = 0, recent = [];
const angCol = a => { const c = new THREE.Color(); c.setHSL(0.62 - 0.62 * a / 90, 0.9, 0.58); return c };   // blue head-on .. red grazing
onB = (id, wp, n, vi, vo) => {
  const sp = Math.hypot(vi[0], vi[1]), cosA = Math.min(1, Math.abs(vi[0] * n[0] + vi[1] * n[1]) / sp), ang = Math.acos(cosA) * 180 / Math.PI;
  const side = Math.sign(vi[0] * n[1] - vi[1] * n[0]) || 1, sgn = ang * side;                                   // signed angle from the normal
  bins[Math.min(17, Math.floor((sgn + 90) / 10))]++; nb++;
  const sr = railPos(wp); pm.push([sr, sgn, ang]); if (pm.length > 40000) pm.shift();
  if (id === -1) { log.push([log.length + 1, sr, sgn]); addLabel(wp, n, ang) }
  if (!marks) return;
  const w = toW(wp, 0.5), c = angCol(ang); mkPos.set([w.x, w.y, w.z], 3 * mk); mkCol.set([c.r, c.g, c.b], 3 * mk); mk = (mk + 1) % MN; mkN = Math.min(MN, mkN + 1);
  if (id === -1) { recent.push({wp, vi: [vi[0] / sp, vi[1] / sp], vo: [vo[0] / sp, vo[1] / sp], ang}); if (recent.length > FN) recent.shift() }
};
function drawLayer() {
  mkG.setDrawRange(0, mkN); mkG.attributes.position.needsUpdate = mkG.attributes.color.needsUpdate = true;
  fanPos.fill(0); recent.forEach((r, i) => { const L = 0.28, p = r.wp, a = toW([p[0] - r.vi[0] * L, p[1] - r.vi[1] * L], 0.55), b = toW(p, 0.55), c = toW([p[0] + r.vo[0] * L, p[1] + r.vo[1] * L], 0.55);
    fanPos.set([a.x, a.y, a.z, b.x, b.y, b.z, b.x, b.y, b.z, c.x, c.y, c.z], i * 12) });
  fanG.attributes.position.needsUpdate = true;
  if (magnet && view === 0) { const w = toW(bp, 0.2); cPos.set([w.x, w.y, w.z], 3 * ck); ck = (ck + 1) % CN; cG.setDrawRange(0, CN); cG.attributes.position.needsUpdate = true }
  drawAngles();
}
const ac = document.getElementById('angles'), ax = ac.getContext('2d');
function drawAngles() {
  const w = ac.clientWidth, h = ac.clientHeight, dpr = Math.min(devicePixelRatio, 2); if (ac.width !== Math.round(w * dpr)) { ac.width = Math.round(w * dpr); ac.height = Math.round(h * dpr) }
  ax.setTransform(dpr, 0, 0, dpr, 0, 0); ax.clearRect(0, 0, w, h); const L = 8, B = h - 18, X = a => L + (w - 2 * L) * (a + 90) / 180, Y = v => B - (B - 22) * v / 0.016;
  ax.fillStyle = '#eef3ee'; ax.font = '12px Hanken Grotesk, sans-serif'; ax.textAlign = 'left'; ax.fillText(`${nb.toLocaleString()} bounces`, L, 13);
  bins.forEach((c, k) => { const v = nb ? c / nb / 10 : 0, col = angCol(Math.abs(k * 10 - 85)); ax.fillStyle = `#${col.getHexString()}`; ax.fillRect(X(-90 + k * 10) + 1, Y(v), X(10) - X(0) - 2, B - Y(v)) });
  ax.strokeStyle = '#eef3ee'; ax.lineWidth = 2; ax.beginPath(); for (let i = 0; i <= 90; i++) { const a = -90 + 2 * i, v = Math.cos(a * Math.PI / 180) / 2 * Math.PI / 180; i ? ax.lineTo(X(a), Y(v)) : ax.moveTo(X(a), Y(v)) } ax.stroke();
  ax.fillStyle = '#9db3a6'; [-90, -45, 0, 45, 90].forEach((a, i) => { ax.textAlign = i === 0 ? 'left' : i === 4 ? 'right' : 'center'; ax.fillText(a + '°', X(a), h - 4) });
  if (view === 0 && recent.length) { ax.textAlign = 'right'; ax.fillStyle = '#ffe08a'; ax.fillText('last bounces: ' + recent.slice(-5).map(r => Math.round(r.ang) + '°').join('  '), w - L, 13) }
}
const mkB = document.getElementById('marks');
mkB.addEventListener('click', () => { marks = !marks; if (!marks) hideLabels(); mkB.setAttribute('aria-pressed', marks); mkPts.visible = fans.visible = curves.visible = marks; document.getElementById('angbox').hidden = !marks });
function clearLayer() { mk = mkN = 0; ck = 0; cPos.fill(0); recent = []; bins.fill(0); nb = 0; log.length = 0; pm.length = 0; logShown = -1; hideLabels(); pmAxes() }
// ---------- measuring: rail position, labels on the felt, log, pattern map ----------
let speed = 1; const log = [], pm = []; let pmDrawn = 0;
function railPos(w) {    // position along the rail, 0..1, counter-clockwise from the bottom-left corner of the straight edge
  const [x, y] = w;
  if (tshape === 'rect') { const P = 12; let s;
    if (Math.abs(y + 1) < 1e-6) s = x + 2; else if (Math.abs(x - 2) < 1e-6) s = 4 + (y + 1); else if (Math.abs(y - 1) < 1e-6) s = 6 + (2 - x); else s = 10 + (1 - y); return s / P }
  const P = 4 + 2 * Math.PI; let s;
  if (Math.abs(x) <= 1 && y < 0) s = x + 1; else if (x > 1) s = 2 + Math.atan2(y, x - 1) + Math.PI / 2;
  else if (Math.abs(x) <= 1 && y > 0) s = 2 + Math.PI + (1 - x); else { let t = Math.atan2(y, x + 1); if (t < 0) t += 2 * Math.PI; s = 4 + Math.PI + (t - Math.PI / 2) }
  return s / P;
}
const LBN = 30, labels = []; let lbk = 0;
for (let i = 0; i < LBN; i++) { const c = document.createElement('canvas'); c.width = 128; c.height = 64; const t = new THREE.CanvasTexture(c);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({map: t, transparent: true, depthWrite: false})); sp.scale.set(2.6, 1.3, 1); sp.visible = false; scene.add(sp); labels.push({c, t, sp}) }
function addLabel(wp, n, ang) {
  if (!marks || view !== 0) return;
  const L = labels[lbk]; lbk = (lbk + 1) % LBN; const x = L.c.getContext('2d'), col = angCol(ang);
  x.clearRect(0, 0, 128, 64); x.fillStyle = 'rgba(6,16,12,.78)'; x.beginPath(); x.roundRect ? x.roundRect(14, 10, 100, 44, 12) : x.rect(14, 10, 100, 44); x.fill();
  x.fillStyle = '#' + col.getHexString(); x.font = 'bold 32px Hanken Grotesk, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(Math.round(ang) + '°', 64, 33);
  L.t.needsUpdate = true; const w = toW([wp[0] + n[0] * 0.17, wp[1] + n[1] * 0.17], 1.1); L.sp.position.copy(w); L.sp.visible = true;
}
function hideLabels() { labels.forEach(l => l.sp.visible = false) }
const pc = document.getElementById('pmap'), px = pc.getContext('2d');
function pmFrame() { const w = pc.clientWidth, h = pc.clientHeight, dpr = Math.min(devicePixelRatio, 2);
  if (pc.width !== Math.round(w * dpr)) { pc.width = Math.round(w * dpr); pc.height = Math.round(h * dpr); pmDrawn = 0 }
  px.setTransform(dpr, 0, 0, dpr, 0, 0); return {w, h, X: s => 34 + (w - 44) * s, Y: a => 10 + (h - 40) * (90 - a) / 180} }
function pmAxes() { const {w, h, X, Y} = pmFrame(); px.fillStyle = '#0c1914'; px.fillRect(0, 0, w, h);
  px.strokeStyle = '#1f3a2d'; px.lineWidth = 1; [-90, -45, 0, 45, 90].forEach(a => { px.beginPath(); px.moveTo(X(0), Y(a)); px.lineTo(X(1), Y(a)); px.stroke() });
  px.fillStyle = '#9db3a6'; px.font = '12px Hanken Grotesk, sans-serif'; px.textAlign = 'right'; [-90, -45, 0, 45, 90].forEach(a => px.fillText(a + '°', X(0) - 4, Y(a) + 4));
  px.textAlign = 'center'; px.fillText('where on the rail (once around the table)', (X(0) + X(1)) / 2, h - 8);
  if (tshape === 'stadium') { const P = 4 + 2 * Math.PI; [[0, 'straight'], [2, 'round end'], [2 + Math.PI, 'straight'], [4 + Math.PI, 'round end']].forEach(([s0, t]) => { px.fillText(t, X((s0 + (t === 'straight' ? 1 : Math.PI / 2)) / P), h - 22) }) }
  else { [[0, 'long side'], [4, 'short'], [6, 'long side'], [10, 'short']].forEach(([s0, t]) => px.fillText(t, X((s0 + (t === 'short' ? 1 : 2)) / 12), h - 22)) }
  pmDrawn = 0 }
function pmDraw() { const {X, Y} = pmFrame(); if (pmDrawn > pm.length) { pmAxes() } for (let i = pmDrawn; i < pm.length; i++) { const [s, a, ab] = pm[i]; px.fillStyle = '#' + angCol(ab).getHexString(); px.fillRect(X(s) - 1, Y(a) - 1, 2.2, 2.2) } pmDrawn = pm.length;
  document.getElementById('pmn').textContent = pm.length.toLocaleString() }
const ro3 = new ResizeObserver(() => { pmAxes() }); ro3.observe(pc);
const tb = document.querySelector('#log tbody'); let logShown = -1;
function logDraw() { if (logShown === log.length) return; logShown = log.length;
  tb.innerHTML = log.slice(-12).reverse().map(([n, sr, a]) => `<tr><td>${n}</td><td>${(sr * 100).toFixed(1)}%</td><td>${a.toFixed(1)}°</td><td>${Math.abs(a).toFixed(1)}°</td></tr>`).join('');
  document.getElementById('logn').textContent = log.length }
document.getElementById('copy').addEventListener('click', async e => { const csv = 'bounce,rail_position_percent,signed_angle_deg,angle_deg\n' + log.map(([n, sr, a]) => `${n},${(sr * 100).toFixed(2)},${a.toFixed(2)},${Math.abs(a).toFixed(2)}`).join('\n');
  try { await navigator.clipboard.writeText(csv); e.target.textContent = 'Copied ' + log.length + ' bounces' } catch (_) { e.target.textContent = 'Copy blocked here' } setTimeout(() => e.target.textContent = 'Copy all as CSV', 2500) });
document.getElementById('spd').addEventListener('input', e => { speed = +e.target.value; document.getElementById('spdv').textContent = speed.toFixed(2) + '×' });
function setTable(t) { tshape = t; document.getElementById('tabS').setAttribute('aria-pressed', t === 'stadium'); document.getElementById('tabR').setAttribute('aria-pressed', t === 'rect');
  document.getElementById('v2').hidden = t === 'rect'; if (t === 'rect' && view === 2) setView(0); rebuildTable(); reset() }
document.getElementById('tabS').addEventListener('click', () => setTable('stadium')); document.getElementById('tabR').addEventListener('click', () => setTable('rect'));




// ---------- marble sets: the zeros, random values in the same range, or the elements ----------
let mset = 'zeros', rseed = 1;
const hueCol = f => { const c = new THREE.Color(); c.setHSL((0.5 + 0.55 * f) % 1, 1, 0.66); return c };
const BLK = {s: 0xff6a4d, p: 0xffd166, d: 0x58b7ff, f: 0xc77dff};
function rng(seed) { let x = (seed * 2654435761) >>> 0; return () => ((x = (x * 1664525 + 1013904223) >>> 0) / 4294967296) }
function marbles(n) {
  if (mset === 'elements') return D.el.map(e => ({v: e.e, c: new THREE.Color(BLK[e.b] || 0xffffff), s: e.s, name: e.n, z: e.z}));
  const zs = D.zeros.slice(0, n);
  if (mset === 'zeros') return zs.map((v, i) => ({v, c: hueCol(i / n), s: ''}));
  const r = rng(rseed), lo = zs[0], hi = zs[n - 1];
  return zs.map(() => lo + (hi - lo) * r()).sort((a, b) => a - b).map((v, i) => ({v, c: hueCol(i / n), s: ''}));
}
const MNAME = {zeros: 'the zeros', random: 'random values (same range as the zeros)', elements: 'the elements (first ionization energy)'};
// symbol labels for element marbles
const ELN = 120, elLab = [];
for (let i = 0; i < ELN; i++) { const c = document.createElement('canvas'); c.width = 64; c.height = 64; const t = new THREE.CanvasTexture(c);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({map: t, transparent: true, depthWrite: false})); sp.scale.set(1.5, 1.5, 1); sp.visible = false; scene.add(sp); elLab.push({c, t, sp}) }
function paintLabels(M) { M.forEach((m, i) => { if (i >= ELN) return; const L = elLab[i], x = L.c.getContext('2d'); x.clearRect(0, 0, 64, 64);
  x.fillStyle = '#' + m.c.getHexString(); x.beginPath(); x.arc(32, 32, 28, 0, 7); x.fill(); x.fillStyle = '#0a1410'; x.font = 'bold 26px Hanken Grotesk, sans-serif';
  x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(m.s, 32, 34); L.t.needsUpdate = true }) }
function hideEl() { elLab.forEach(l => l.sp.visible = false) }
let M1 = marbles(120), N1 = M1.length;

// ---------- view 3: the paths of the first 100 zeros, kept on the felt ----------
let ZP = 100, MS = []; let zrule = 'angle', zbounce = 5, zpaths = [], zshown = 0, zlast = 0;
const zgrp = new THREE.Group(); scene.add(zgrp);
function simPath(i) {
  const g = MS[i].v, vmin = MS.reduce((m, o) => Math.min(m, o.v), Infinity), p = [-1.5, 0.2]; let v, sp = 1; const keepMag = magnet, keepCb = onB; let nb = 0;
  if (zrule === 'angle') { const a = g % (2 * Math.PI); v = [Math.cos(a), Math.sin(a)]; magnet = false }
  else { sp = 0.9 * Math.sqrt(g / vmin); v = [Math.cos(0.62) * sp, Math.sin(0.62) * sp]; magnet = true }
  onB = () => { nb++ }; const pts = [[p[0], p[1]]]; const dt = 0.004 / sp; let guard = 0;
  while (nb < zbounce && guard++ < 400000) { const before = nb; step(p, v, dt, -2); if (nb !== before || guard % 6 === 0) pts.push([p[0], p[1]]) }
  magnet = keepMag; onB = keepCb; return pts;
}
function buildZeroPaths() {
  zgrp.children.slice().forEach(c => { c.geometry.dispose(); zgrp.remove(c) }); zpaths = []; MS = marbles(100); ZP = MS.length;
  for (let i = 0; i < ZP; i++) { const pts = simPath(i), arr = new Float32Array(pts.length * 3);
    pts.forEach((q, k) => { const w = toW(q, 0.08 + i * 0.004); arr.set([w.x, w.y, w.z], 3 * k) });
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(arr, 3)); geo.setDrawRange(0, 0);
    const c = MS[i].c;
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({color: c, transparent: true, opacity: 0.95})); zgrp.add(line); zpaths.push({line, n: pts.length, t: null}) }
  zshown = 0; zlast = clockT;
}
function runZeroPaths() {
  const every = 0.45 / speed; if (zshown < ZP && clockT - zlast > every) { zpaths[zshown].t = clockT; zshown++; zlast = clockT }
  zpaths.forEach(z => { if (z.t === null) return; const f = Math.min(1, (clockT - z.t) * speed / 1.2); z.line.geometry.setDrawRange(0, Math.max(2, Math.floor(z.n * f))) });
  hs.textContent = `Marbles: ${MNAME[mset]}. ` + (zrule === 'angle' ? 'Same start; each aimed at its own value read as an angle. ' : 'Magnet on. Same start and direction; each value sets the energy, so larger values curl wider. ')
    + `${zshown} of ${ZP} drawn, ${zbounce} bounces each.`;
}

const msB = document.getElementById('mset'), rdB = document.getElementById('redraw');
function msRefresh() { msB.textContent = 'Marbles: ' + {zeros: 'the zeros', random: 'random (same range)', elements: 'the elements'}[mset]; rdB.hidden = mset !== 'random' || (view !== 1 && view !== 3); msB.hidden = view !== 1 && view !== 3 }
msB.addEventListener('click', () => { mset = {zeros: 'random', random: 'elements', elements: 'zeros'}[mset]; msRefresh(); if (view === 3) buildZeroPaths(); else reset() });
rdB.addEventListener('click', () => { rseed++; if (view === 3) buildZeroPaths(); else reset() });

document.getElementById('zr').addEventListener('click', e => { zrule = zrule === 'angle' ? 'energy' : 'angle'; e.target.textContent = zrule === 'angle' ? 'Rule: direction from the zero' : 'Rule: energy from the zero (magnet)'; buildZeroPaths() });
document.getElementById('zb').addEventListener('change', e => { zbounce = +e.target.value; document.getElementById('zbv').textContent = zbounce; buildZeroPaths() });
document.getElementById('zall').addEventListener('click', () => { zpaths.forEach((z, i) => { z.t = clockT - 99 }); zshown = ZP });

// views
let view = 0; const ht = document.getElementById('ht'), hs = document.getElementById('hs');
const TXT = ['One ball', 'Marbles', 'The table vibrating', 'Lasting paths'];
function reset() {
  bp = [-1.4, 0.3]; bv = [Math.cos(0.7) * 1.6, Math.sin(0.7) * 1.6]; tr = [];
  M1 = marbles(NZ); N1 = Math.min(NZ, M1.length); const vmin1 = M1.reduce((m, o) => Math.min(m, o.v), Infinity); zG.setDrawRange(0, N1); if (mset === 'elements') paintLabels(M1); hideEl();
  for (let i = 0; i < N1; i++) { zp[i] = [-1.5, 0.2]; const sp = 0.9 * Math.sqrt(M1[i].v / vmin1), a = 0.62 + i * 0.0006; zv[i] = [Math.cos(a) * sp, Math.sin(a) * sp] }
  gPos.fill(0); T0 = clockT; if (typeof clearLayer === 'function') clearLayer();
}
let clockT = 0, T0 = 0;
function setView(v) { view = v; [0, 1, 2, 3].forEach(k => document.getElementById('v' + k).setAttribute('aria-pressed', k === v));
  ball.visible = trail.visible = v === 0; zPts.visible = ghosts.visible = v === 1; mem.visible = v === 2; felt.visible = base.visible = v !== 2;
  document.getElementById('ml').hidden = v !== 2; zgrp.visible = v === 3; document.getElementById('zctl').hidden = v !== 3; if (v === 3) { if (tshape !== 'stadium') setTable('stadium'); buildZeroPaths() } ht.textContent = TXT[v]; reset(); msRefresh() }
[0, 1, 2, 3].forEach(k => document.getElementById('v' + k).addEventListener('click', () => setView(k)));
const magB = document.getElementById('mag'); magB.addEventListener('click', () => { magnet = !magnet; magB.setAttribute('aria-pressed', magnet); magB.textContent = magnet ? 'Magnet on' : 'Magnet off'; reset() });
document.getElementById('rs').addEventListener('click', reset);
document.getElementById('mode').addEventListener('input', e => { mode = +e.target.value });
// camera
let yaw = 0.35, pitch = 0.72, dist = 52, drag = null, auto = true;
cv.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY, yaw, pitch}; cv.setPointerCapture(e.pointerId); auto = false });
cv.addEventListener('pointermove', e => { if (!drag) return; yaw = drag.yaw - (e.clientX - drag.x) * 0.008; pitch = Math.max(0.1, Math.min(1.45, drag.pitch + (e.clientY - drag.y) * 0.006)) });
cv.addEventListener('pointerup', () => { drag = null; setTimeout(() => auto = true, 4000) });
cv.addEventListener('wheel', e => { e.preventDefault(); dist = Math.max(25, Math.min(110, dist + e.deltaY * 0.05)) }, {passive: false});
function size() { const w = cv.clientWidth, h = cv.clientHeight; R3.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix() }
const ro = new ResizeObserver(size); ro.observe(cv);
setView(0);
let last = performance.now();
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now; clockT += dt;
  if (auto && !reduce) yaw += 0.0018;
  cam.position.set(Math.sin(yaw) * Math.cos(pitch) * dist, Math.sin(pitch) * dist, Math.cos(yaw) * Math.cos(pitch) * dist); cam.lookAt(0, 0, 0);
  const sub = 24, h = (reduce ? 0.2 : 1) * speed * dt / sub;
  if (view === 0) {
    for (let k = 0; k < sub; k++) { step(bp, bv, h, -1); if (k % 3 === 0) tr.push([bp[0], bp[1]]) }
    if (tr.length > TN) tr = tr.slice(tr.length - TN);
    for (let i = 0; i < TN; i++) { const q = tr[Math.max(0, tr.length - TN + i)] || bp, w = toW(q, 0.12), f = i / TN;
      trailPos[3 * i] = w.x; trailPos[3 * i + 1] = w.y; trailPos[3 * i + 2] = w.z; const g = 0.25 + 0.75 * f ** 2; trailCol[3 * i] = 0.3 + 0.7 * g; trailCol[3 * i + 1] = 0.5 + 0.5 * g; trailCol[3 * i + 2] = 0.85 }
    trailG.attributes.position.needsUpdate = trailG.attributes.color.needsUpdate = true; ball.position.copy(toW(bp));
    hs.textContent = magnet ? 'The magnet curls every path. Run it backwards and it no longer fits the table.' : 'Rounded ends make the bounces unstable: the path never repeats and covers the whole felt.';
  } else if (view === 1) {
    for (let i = 0; i < N1; i++) { for (let k = 0; k < sub; k++) step(zp[i], zv[i], h, i); const w = toW(zp[i], 0.35), c = M1[i].c;
      if (mset === 'elements') { const L = elLab[i]; L.sp.visible = true; L.sp.position.set(w.x, 1.2, w.z) }
      zPos[3 * i] = w.x; zPos[3 * i + 1] = w.y; zPos[3 * i + 2] = w.z; zCol[3 * i] = c.r; zCol[3 * i + 1] = c.g; zCol[3 * i + 2] = c.b;
      const g = (Math.floor(clockT * 12) % ghostN) * NZ + i; gPos[3 * g] = w.x; gPos[3 * g + 1] = 0.15; gPos[3 * g + 2] = w.z; gCol[3 * g] = c.r; gCol[3 * g + 1] = c.g; gCol[3 * g + 2] = c.b }
    zG.attributes.position.needsUpdate = zG.attributes.color.needsUpdate = true; gG.attributes.position.needsUpdate = gG.attributes.color.needsUpdate = true;
    const tt = clockT - T0; hs.textContent = (mset === 'elements' ? `${N1} elements, each marble's speed set by its first ionization energy (Cs 3.9 eV slowest, He 24.6 eV fastest). Colours: s, p, d, f blocks. ` : `${N1} marbles: ${MNAME[mset]}, all launched from one spot. `) + (tt < 4 ? 'Watch them split apart.' : 'Chaos has spread them over the whole table: no element, and no zero, keeps a place of its own.');
  } else if (view === 3) { runZeroPaths() } else {
    const M = D.modes[mode], w = (reduce ? 0 : 1) * 2.2 * Math.sqrt(M.E / D.modes[0].E) ** 0.5, a = Math.cos(clockT * w) * 3.2;
    for (let k = 0; k < GX * GY; k++) { const v = M.g[k] / 100 * a; mPos[3 * k + 1] = v; const t = Math.max(-1, Math.min(1, v / 3.2));
      if (t >= 0) { mCol[3 * k] = 0.09 + 0.91 * t; mCol[3 * k + 1] = 0.39 + 0.03 * t; mCol[3 * k + 2] = 0.25 + 0.05 * t } else { mCol[3 * k] = 0.09 - 0.0 * t; mCol[3 * k + 1] = 0.39 - 0.33 * t; mCol[3 * k + 2] = 0.25 - 0.75 * t } }
    memG.attributes.position.needsUpdate = memG.attributes.color.needsUpdate = true; memG.computeVertexNormals();
    hs.textContent = `Quantum note number ${M.n} of the table (energy ${M.E}). Higher notes make finer, more tangled patterns. Use the slider.`;
  }
  if (view !== 2 && view !== 3) drawLayer(); pmDraw(); logDraw(); if (view !== 0) hideLabels(); if (view !== 1 || mset !== 'elements') hideEl(); mkPts.visible = fans.visible = marks && view < 2; curves.visible = marks && magnet && view === 0;
  R3.render(scene, cam); requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
// gap histograms
const P = s => Math.exp(-s), GOE = s => Math.PI / 2 * s * Math.exp(-Math.PI * s * s / 4), GUE = s => 32 / Math.PI ** 2 * s * s * Math.exp(-4 * s * s / Math.PI);
const panels = [['rectangle', 'Rectangle table (orderly)', '#f4efe2', 'Matches the orderly curve: levels bunch up, many tiny gaps.'],
  ['stadium', 'Stadium table (chaotic)', '#58b7ff', 'Tiny gaps vanish: levels repel, like a chaotic system that can run backwards.'],
  ['magnet60', 'Stadium + magnet', '#ffb347', 'Repels harder: closer to the thick curve, the zeros\u2019 pattern.'],
  ['zeta', 'Riemann zeros', '#ff6a4d', 'The thick curve: chaotic, with no way back in time.']];
const KS = {rectangle: '0.05 / 0.18 / 0.25', stadium: '0.19 / 0.04 / 0.11', magnet60: '0.27 / 0.05 / 0.05', zeta: '0.34 / 0.13 / 0.06'};
const four = document.getElementById('four');
four.innerHTML = panels.map(([k, t, c, d]) => `<figure><canvas id="h_${k}"></canvas><figcaption><b style="color:${c}">${t}</b>${d}<br><span class="note">KS orderly / reversible / zeros-type: ${KS[k]}</span></figcaption></figure>`).join('');
function drawAll() { panels.forEach(([k, , c]) => { const cvs = document.getElementById('h_' + k), x = cvs.getContext('2d'), w = cvs.clientWidth, hh = cvs.clientHeight, dpr = Math.min(devicePixelRatio, 2);
  cvs.width = w * dpr; cvs.height = hh * dpr; x.setTransform(dpr, 0, 0, dpr, 0, 0); const Lm = 10, B = hh - 22, Sx = 3, bins = 15, bw = Sx / bins, X = s => Lm + (w - 2 * Lm) * s / Sx, Y = v => B - (B - 10) * v / 1.15;
  const s = D.sp[k], cnt = new Array(bins).fill(0); s.forEach(v => { const b = Math.floor(v / bw); if (b < bins) cnt[b]++ });
  x.globalAlpha = 0.8; x.fillStyle = c; cnt.forEach((n, b) => { const v = n / s.length / bw; x.fillRect(X(b * bw) + 1, Y(v), X(bw) - Lm - 2, B - Y(v)) }); x.globalAlpha = 1;
  const cur = (f, lw, dash) => { x.strokeStyle = '#eef3ee'; x.lineWidth = lw; x.setLineDash(dash); x.beginPath(); for (let i = 0; i <= 150; i++) { const ss = Sx * i / 150; i ? x.lineTo(X(ss), Y(f(ss))) : x.moveTo(X(ss), Y(f(ss))) } x.stroke(); x.setLineDash([]) };
  cur(P, 1.5, [5, 4]); cur(GOE, 1, []); cur(GUE, 3, []);
  x.fillStyle = '#9db3a6'; x.font = '12px Hanken Grotesk, sans-serif'; x.textAlign = 'center'; [0, 1, 2, 3].forEach(t => x.fillText(t, X(t), hh - 6)) }) }
const ro2 = new ResizeObserver(drawAll); ro2.observe(four);
}
