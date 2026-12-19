{
const Z = DATA.zeros, SIG = 0.35, E0 = 10, E1 = 80, NE = 420;
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
// primes
const PR = []; for (let n = 2; PR.length < 303; n++) { let ok = true; for (let q = 2; q * q <= n; q++) if (n % q === 0) { ok = false; break } if (ok) PR.push(n) }
const Es = Array.from({length: NE}, (_, i) => E0 + (E1 - E0) * i / (NE - 1));
// true smoothed density of zeros
const truth = Es.map(E => Z.reduce((s, g) => s + Math.exp(-((E - g) ** 2) / (2 * SIG * SIG)), 0) / (SIG * Math.sqrt(2 * Math.PI)));
// cached prime terms: term[k][i] = contribution of prime k at E_i (sign -1)
const term = PR.map(p => { const lp = Math.log(p); return Es.map(E => { let s = 0; for (let m = 1; m <= 7; m++) { const L = m * lp; s += lp / p ** (m / 2) * Math.cos(E * L) * Math.exp(-((L * SIG) ** 2) / 2) } return s / Math.PI }) });
const smooth = Es.map(E => Math.log(E / (2 * Math.PI)) / (2 * Math.PI));
let nP = 1, sign = -1;
function density() { const d = smooth.slice(); for (let k = 0; k < nP; k++) { const t = term[k]; for (let i = 0; i < NE; i++) d[i] += sign * t[i] } return d }
function corr(a, b) { const n = a.length; let ma = 0, mb = 0; for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i] } ma /= n; mb /= n; let sab = 0, saa = 0, sbb = 0; for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y } return sab / Math.sqrt(saa * sbb) }

// ---------- 3D ----------
const cv = document.getElementById('scene');
const R3 = new THREE.WebGLRenderer({canvas: cv, antialias: true}); R3.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x040e12); scene.fog = new THREE.Fog(0x040e12, 70, 150);
const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 400);
scene.add(new THREE.AmbientLight(0x88aabb, 0.55)); const key = new THREE.PointLight(0xffffff, 1.1); key.position.set(30, 40, 40); scene.add(key);
const rim = new THREE.PointLight(0xff6a4d, 0.6); rim.position.set(-40, -10, -30); scene.add(rim);
const Y = E => (E - 45) * 0.62;                      // height of energy E
const world = new THREE.Group(); scene.add(world);
// axis
const axG = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, Y(E0) - 3, 0), new THREE.Vector3(0, Y(E1) + 3, 0)]);
world.add(new THREE.Line(axG, new THREE.LineBasicMaterial({color: 0x2a5560})));
// zero rings
const RING_R = 5.6, rings = [];
Z.filter(g => g < E1).forEach(g => { const m = new THREE.Mesh(new THREE.TorusGeometry(RING_R, 0.07, 8, 96), new THREE.MeshBasicMaterial({color: 0xdff4ff, transparent: true, opacity: 0.85}));
  m.rotation.x = Math.PI / 2; m.position.y = Y(g); world.add(m); rings.push(m) });
// shape (lathe) built from primes
const shapeMat = new THREE.MeshPhongMaterial({color: 0xff6a4d, emissive: 0x3a0d05, shininess: 60, transparent: true, opacity: 0.78, side: THREE.DoubleSide});
const wireMat = new THREE.MeshBasicMaterial({color: 0xffb3a1, wireframe: true, transparent: true, opacity: 0.12});
let shape = null, wire = null;
function rebuild() {
  const d = density(), pts = [];
  for (let i = 0; i < NE; i += 2) pts.push(new THREE.Vector2(Math.max(0.12, 0.6 + 4.2 * d[i]), Y(Es[i])));
  const g = new THREE.LatheGeometry(pts, 72);
  if (shape) { shape.geometry.dispose(); shape.geometry = g; wire.geometry = g } else { shape = new THREE.Mesh(g, shapeMat); wire = new THREE.Mesh(g, wireMat); world.add(shape); world.add(wire) }
  const c = corr(d, truth);
  document.getElementById('np').textContent = nP;
  document.getElementById('fit').textContent = `largest prime ${PR[nP - 1]} · match with the zeros: ${(100 * Math.max(0, c)).toFixed(1)}%` + (sign > 0 ? ' (sign flipped: pinches)' : '');
  document.getElementById('pr').value = nP;
}
// prime orbits around the base
const orbits = []; const ORB_N = 30;
for (let k = 0; k < ORB_N; k++) {
  const p = PR[k], lp = Math.log(p), r = 0.55 + 0.55 * lp, ang = k / ORB_N * Math.PI * 2, R = 13 + (k % 2) * 2.6;
  const grp = new THREE.Group(); grp.position.set(Math.cos(ang) * R, Y(E0) - 1 + (k % 3) * 1.4, Math.sin(ang) * R); grp.rotation.set(0.9 + 0.3 * Math.sin(k), ang, 0.4 * Math.cos(2 * k));
  const loop = new THREE.Mesh(new THREE.TorusGeometry(r, 0.05, 6, 64), new THREE.MeshBasicMaterial({color: 0x5fd3b8, transparent: true, opacity: 0.7}));
  const bead = new THREE.Mesh(new THREE.SphereGeometry(0.22, 12, 12), new THREE.MeshBasicMaterial({color: 0xffffff}));
  grp.add(loop); grp.add(bead); grp.scale.setScalar(0.001); world.add(grp);
  orbits.push({grp, bead, r, period: lp, k});
}
// drag to rotate, wheel/pinch to zoom
let yaw = 0.6, pitch = 0.3, dist = 58, drag = null, auto = true;
cv.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY, yaw, pitch}; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; auto = false });
cv.addEventListener('pointermove', e => { if (!drag) return; yaw = drag.yaw - (e.clientX - drag.x) * 0.008; pitch = Math.max(-1.2, Math.min(1.2, drag.pitch + (e.clientY - drag.y) * 0.006)) });
cv.addEventListener('pointerup', () => { drag = null; cv.style.cursor = 'grab'; setTimeout(() => auto = true, 4000) });
cv.addEventListener('wheel', e => { e.preventDefault(); dist = Math.max(40, Math.min(150, dist + e.deltaY * 0.05)) }, {passive: false});
function size() { const w = cv.clientWidth, h = cv.clientHeight; R3.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix() }
const ro = new ResizeObserver(size); ro.observe(cv);
// controls
let playing = !reduce, lastStep = 0;
const playB = document.getElementById('play'), signB = document.getElementById('sign'), slider = document.getElementById('pr');
function setPlay(v) { playing = v; playB.setAttribute('aria-pressed', v); playB.textContent = v ? 'Pause building' : 'Keep building' }
setPlay(playing);
playB.addEventListener('click', () => setPlay(!playing));
slider.addEventListener('input', () => { nP = +slider.value; setPlay(false); rebuild() });
signB.addEventListener('click', () => { sign = -sign; signB.setAttribute('aria-pressed', sign > 0); signB.textContent = sign > 0 ? 'Back to the primes (−)' : 'Flip the sign (+)'; rebuild() });
if (reduce) nP = 200;
rebuild();
const clock = new THREE.Clock();
function frame() {
  const t = clock.getElapsedTime();
  if (playing && t - lastStep > (nP < 12 ? 0.7 : nP < 60 ? 0.18 : 0.06)) { lastStep = t; nP = nP >= PR.length ? 1 : nP + 1; rebuild() }
  if (auto && !reduce) yaw += 0.0025;
  cam.position.set(Math.sin(yaw) * Math.cos(pitch) * dist, Math.sin(pitch) * dist + 4, Math.cos(yaw) * Math.cos(pitch) * dist); cam.lookAt(0, -5, 0);
  if (shape && !reduce) { shape.rotation.y = t * 0.25; wire.rotation.y = t * 0.25 }
  rings.forEach((m, i) => m.material.opacity = 0.55 + 0.35 * Math.sin(t * 2 + i * 0.7) ** 2);
  orbits.forEach(o => { const on = o.k < nP; const s = o.grp.scale.x, tgt = on ? 1 : 0.001; o.grp.scale.setScalar(s + (tgt - s) * 0.12);
    const a = reduce ? 0 : t * 2.4 / o.period; o.bead.position.set(Math.cos(a) * o.r, Math.sin(a) * o.r, 0) });
  R3.render(scene, cam); requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ---------- ladders (2D, scrolling) ----------
const lc = document.getElementById('ladders'), lx = lc.getContext('2d');
const norm = a => { const m = a.reduce((s, x) => s + x, 0) / a.length; return a.map(x => x / m) };
const sets = [{name: 'zeta zeros', s: norm(DATA.s_zeta), col: '#ff6a4d'}, {name: 'chaotic', s: norm(DATA.s_gue), col: '#dff4ff'}, {name: 'orderly', s: norm(DATA.s_poisson), col: '#5fd3b8'}];
sets.forEach(o => { let y = 0; o.lv = o.s.map(g => (y += g)) });
function drawLadders(t) {
  const w = lc.clientWidth, h = lc.clientHeight, dpr = Math.min(devicePixelRatio, 2); if (lc.width !== w * dpr) { lc.width = w * dpr; lc.height = h * dpr }
  lx.setTransform(dpr, 0, 0, dpr, 0, 0); lx.clearRect(0, 0, w, h); const col = w / 3, px = 26, off = reduce ? 0 : (t * 0.6) % 200;
  sets.forEach((o, j) => { const x0 = j * col + col * 0.18, x1 = j * col + col * 0.82;
    lx.fillStyle = '#8fb0b8'; lx.font = '13px Hanken Grotesk, sans-serif'; lx.textAlign = 'center'; lx.fillText(o.name, j * col + col / 2, h - 6);
    lx.strokeStyle = o.col; lx.lineWidth = 2;
    o.lv.forEach(L => { const y = h - 24 - (L - off) * px; if (y > 0 && y < h - 22) { lx.beginPath(); lx.moveTo(x0, y); lx.lineTo(x1, y); lx.stroke() } });
  });
  requestAnimationFrame(() => drawLadders(performance.now() / 1000));
}
drawLadders(0);
// ---------- histogram ----------
const hc = document.getElementById('hist'), hx = hc.getContext('2d');
function drawHist() {
  const w = hc.clientWidth, h = hc.clientHeight, dpr = Math.min(devicePixelRatio, 2); hc.width = w * dpr; hc.height = h * dpr; hx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const L = 44, B = h - 30, S = 3, bins = 15, bw = S / bins, xs = s => L + (w - L - 12) * s / S, ys = v => B - (B - 12) * v / 1.1;
  const sz = sets[0].s, cnt = new Array(bins).fill(0); sz.forEach(s => { const k = Math.floor(s / bw); if (k < bins) cnt[k]++ });
  hx.fillStyle = 'rgba(255,106,77,.75)'; cnt.forEach((c, k) => { const v = c / sz.length / bw; hx.fillRect(xs(k * bw) + 1, ys(v), xs(bw) - L - 2, B - ys(v)) });
  const curve = (f, col, dash) => { hx.strokeStyle = col; hx.lineWidth = 2.5; hx.setLineDash(dash); hx.beginPath(); for (let i = 0; i <= 200; i++) { const s = S * i / 200, y = ys(f(s)); i ? hx.lineTo(xs(s), y) : hx.moveTo(xs(s), y) } hx.stroke(); hx.setLineDash([]) };
  curve(s => 32 / Math.PI ** 2 * s * s * Math.exp(-4 * s * s / Math.PI), '#dff4ff', []);
  curve(s => Math.exp(-s), '#5fd3b8', [6, 5]);
  hx.fillStyle = '#8fb0b8'; hx.font = '13px Hanken Grotesk, sans-serif'; hx.textAlign = 'center';
  for (let s = 0; s <= S; s++) hx.fillText(s, xs(s), B + 18); hx.fillText('gap ÷ average gap', (L + w) / 2, h - 1);
  hx.textAlign = 'left'; hx.fillStyle = '#dff4ff'; hx.fillText('chaotic (GUE)', xs(1.55), ys(0.88)); hx.fillStyle = '#5fd3b8'; hx.fillText('orderly (Poisson)', xs(0.12), ys(1.02));
  hx.strokeStyle = '#16323a'; hx.beginPath(); hx.moveTo(L, B); hx.lineTo(w - 8, B); hx.stroke();
}
const ro2 = new ResizeObserver(drawHist); ro2.observe(hc);
}
