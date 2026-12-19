const S = D.sets, COLS = [0x58b7ff, 0x7ad7ff, 0xffd166, 0x9aa7a0], NAMES = ['Erbium-166 (measured)', 'Thorium-232 (measured)', 'Zeta zeros', 'Random'];
const NL = 100, SC = 0.42, cv = document.getElementById('scene');
const R = new THREE.WebGLRenderer({canvas: cv, antialias: true, alpha: true}); R.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(45, 1, 0.1, 500);
scene.add(new THREE.AmbientLight(0xffffff, 0.55)); const dl = new THREE.DirectionalLight(0xffffff, 0.8); dl.position.set(10, 30, 20); scene.add(dl);
const H = NL * SC, rungs = [], X0 = -12;
const base = new THREE.Mesh(new THREE.CylinderGeometry(17, 17, 0.4, 64), new THREE.MeshStandardMaterial({color: 0x10241a, roughness: 0.9})); base.position.y = -0.4; scene.add(base);
function label(t, col) { const c = document.createElement('canvas'); c.width = 512; c.height = 96; const x = c.getContext('2d'); x.fillStyle = '#' + new THREE.Color(col).getHexString(); x.font = 'bold 44px Hanken Grotesk, sans-serif'; x.textAlign = 'center'; x.fillText(t, 256, 60);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(c), transparent: true})); s.scale.set(9, 1.7, 1); return s }
S.forEach((set, j) => {
  const x = X0 + j * 8, xs = set.x.slice(0, NL + 1), m = xs.length > 1 ? (xs[xs.length - 1] - xs[0]) / (xs.length - 1) : 1;
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, H, 8), new THREE.MeshStandardMaterial({color: 0x2a4a3a})); pole.position.set(x, H / 2, 0); scene.add(pole);
  xs.forEach((v, i) => { const gap = i ? (v - xs[i - 1]) / m : 9, near = gap < 0.25;
    const mat = new THREE.MeshStandardMaterial({color: near ? 0xff6a4d : COLS[j], emissive: near ? 0xff6a4d : COLS[j], emissiveIntensity: 0.35, roughness: 0.4});
    const r = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.09, 1.2), mat); r.position.set(x, (v / m) * SC, 0); scene.add(r); rungs.push({r, mat, near, j, gap, y: r.position.y, base: near ? 0xff6a4d : COLS[j]}) });
  const l = label(NAMES[j].replace(' (measured)', ''), COLS[j]); l.position.set(x, H + 2.6, 0); scene.add(l) });
const ring = new THREE.Mesh(new THREE.TorusGeometry(16, 0.06, 6, 96), new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.5})); ring.rotation.x = Math.PI / 2; scene.add(ring);
let spin = true, scan = true, onlyRed = false, ang = 0, sy = 0, last = performance.now();
const B = id => document.getElementById(id);
B('spin').onclick = e => { spin = !spin; e.target.setAttribute('aria-pressed', spin) };
B('scan').onclick = e => { scan = !scan; e.target.setAttribute('aria-pressed', scan); ring.visible = scan };
B('red').onclick = e => { onlyRed = !onlyRed; e.target.setAttribute('aria-pressed', onlyRed); rungs.forEach(o => o.r.visible = !onlyRed || o.near) };
let drag = null, tilt = 0.16, zoom = 1;
cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId) });
cv.addEventListener('pointermove', e => { if (!drag) return; ang -= (e.clientX - drag[0]) * 0.006; tilt = Math.max(-0.2, Math.min(1.2, tilt + (e.clientY - drag[1]) * 0.004)); drag = [e.clientX, e.clientY] });
cv.addEventListener('pointerup', () => drag = null);
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.4, Math.min(2.2, zoom * (1 + e.deltaY * 0.001))) }, {passive: false});
const reds = S.map((s, j) => rungs.filter(o => o.j === j && o.near).length);
B('hud').textContent = 'Near-collisions in the first 100 rungs: ' + NAMES.map((n, j) => `${n} ${reds[j]}`).join(', ') + '. Drag to turn, scroll to zoom.';

// ---- music: each rung is a note; rhythm = the levels, pitch = the gap below ----
let AC = null, playOn = false, only = -1, prevSy = 0;
const SCALE = [0, 2, 4, 7, 9], WAVE = ['triangle', 'square', 'sine', 'sawtooth'], OCT = [0, -12, 12, 0], VOL = [0.16, 0.06, 0.2, 0.07];
function noteOf(gap) { const k = Math.max(0, Math.min(14, Math.round((2.6 - Math.min(gap, 2.6)) / 2.6 * 14))); return 57 + 12 * Math.floor(k / 5) + SCALE[k % 5] }
function play(j, gap) { if (!AC) return; const t = AC.currentTime, o = AC.createOscillator(), g = AC.createGain(), m = noteOf(gap) + OCT[j];
  o.type = WAVE[j]; o.frequency.value = 440 * Math.pow(2, (m - 69) / 12); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(VOL[j], t + 0.01); g.gain.exponentialRampToValueAtTime(0.0008, t + 0.45);
  o.connect(g).connect(AC.destination); o.start(t); o.stop(t + 0.5) }
const sb = B('snd'); const opts = ['All four'].concat(NAMES.map(n => n.replace(' (measured)', '')));
opts.forEach((n, k) => { const b = document.createElement('button'); b.textContent = n; b.setAttribute('aria-pressed', k === 0); b.onclick = () => { only = k - 1; [...sb.children].slice(1).forEach((c, i) => c.setAttribute('aria-pressed', i === k)) }; sb.appendChild(b) });
B('mute').onclick = e => { if (!AC) AC = new (window.AudioContext || window.webkitAudioContext)(); AC.resume(); playOn = !playOn; e.target.setAttribute('aria-pressed', playOn); e.target.textContent = playOn ? 'Stop the music' : 'Play the ladders as music';
  if (playOn && !scan) B('scan').click() };
function sound() { if (playOn && scan) { const a = prevSy, b = sy; rungs.forEach(o => { if ((only < 0 || o.j === only) && (b >= a ? (o.y > a && o.y <= b) : (o.y > a || o.y <= b))) play(o.j, o.gap) }) } prevSy = sy }
function frame(t) {
  const dt = Math.min(0.05, (t - last) / 1000); last = t; if (spin && !drag) ang += dt * 0.12;
  if (scan) { sy = (sy + dt * 3.2) % (H + 4); ring.position.y = sy } sound();
  rungs.forEach(o => { const d = Math.abs(o.y - sy); o.mat.emissiveIntensity = scan && d < 0.6 ? 1.4 : 0.35 });
  const w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== Math.floor(w * R.getPixelRatio())) { R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix() }
  const r = 66 * zoom, cy = H * 0.47; cam.position.set(Math.sin(ang) * r * Math.cos(tilt), cy + Math.sin(tilt) * r, Math.cos(ang) * r * Math.cos(tilt)); cam.lookAt(0, cy, 0);
  R.render(scene, cam); requestAnimationFrame(frame) }
requestAnimationFrame(frame);
// ---- charts ----
const LAW = {Poisson: s => Math.exp(-s), GOE: s => Math.PI / 2 * s * Math.exp(-Math.PI * s * s / 4), GUE: s => 32 / Math.PI ** 2 * s * s * Math.exp(-4 * s * s / Math.PI)};
const LC = {Poisson: '#9aa7a0', GOE: '#58b7ff', GUE: '#ffd166'};
function ctx(id) { const c = B(id), r = devicePixelRatio || 1; c.width = c.clientWidth * r; c.height = c.clientHeight * r; const x = c.getContext('2d'); x.scale(r, r); return [x, c.clientWidth, c.clientHeight] }
let hs = 0;
function hist() { const [x, W, Hh] = ctx('hist'), s = S[hs].s, nb = 16, mx = 3.2, bw = mx / nb, cnt = new Array(nb).fill(0);
  s.forEach(v => { const b = Math.floor(v / bw); if (b < nb) cnt[b]++ }); const P = (v) => Hh - 30 - v / 1.1 * (Hh - 50), X = v => 40 + v / mx * (W - 56);
  x.strokeStyle = '#1f3a2d'; x.fillStyle = '#9db3a6'; x.font = '12px Hanken Grotesk, sans-serif';
  for (let k = 0; k <= 3; k++) { x.fillText(k, X(k) - 3, Hh - 12) } x.fillText('gap (average = 1)', W / 2 - 40, Hh - 0);
  cnt.forEach((c, b) => { const d = c / s.length / bw; x.fillStyle = '#' + new THREE.Color(COLS[hs]).getHexString() + '99'; x.fillRect(X(b * bw) + 1, P(d), X(bw) - X(0) - 2, Hh - 30 - P(d)) });
  for (const k in LAW) { x.strokeStyle = LC[k]; x.lineWidth = 2.2; x.beginPath(); for (let i = 0; i <= 200; i++) { const v = i / 200 * mx; i ? x.lineTo(X(v), P(LAW[k](v))) : x.moveTo(X(v), P(LAW[k](v))) } x.stroke() }
  let ly = 18; for (const k in LAW) { x.fillStyle = LC[k]; x.fillRect(W - 110, ly - 9, 14, 4); x.fillText(k, W - 90, ly - 4); ly += 18 } }
const hb = B('hsel'); S.forEach((s, j) => { const b = document.createElement('button'); b.textContent = NAMES[j]; b.setAttribute('aria-pressed', j === 0); b.onclick = () => { hs = j; [...hb.children].forEach((c, k) => c.setAttribute('aria-pressed', k === j)); hist() }; hb.appendChild(b) });
function nv() { const [x, W, Hh] = ctx('nv'), Ls = D.Ls, ym = 6.2, X = v => 40 + v / 6 * (W - 56), Y = v => Hh - 30 - Math.min(v, ym) / ym * (Hh - 50);
  x.fillStyle = '#9db3a6'; x.font = '12px Hanken Grotesk, sans-serif'; for (let k = 0; k <= 6; k += 2) x.fillText(k, X(k) - 3, Hh - 12); x.fillText('window width', W / 2 - 34, Hh); for (let k = 0; k <= 6; k += 2) x.fillText(k, 14, Y(k) + 4);
  for (const k in D.nvth) { x.setLineDash([6, 5]); x.strokeStyle = LC[k]; x.lineWidth = 1.6; x.beginPath(); D.nvth[k].forEach((v, i) => i ? x.lineTo(X(Ls[i]), Y(v)) : x.moveTo(X(Ls[i]), Y(v))); x.stroke() }
  x.setLineDash([]); S.forEach((s, j) => { x.strokeStyle = '#' + new THREE.Color(COLS[j]).getHexString(); x.lineWidth = 3; x.beginPath(); s.nv.forEach((v, i) => i ? x.lineTo(X(Ls[i]), Y(v)) : x.moveTo(X(Ls[i]), Y(v))); x.stroke();
    x.fillStyle = x.strokeStyle; x.fillText(NAMES[j], X(Ls[Ls.length - 1]) - 150, Y(s.nv[s.nv.length - 1]) - 8 + (j === 1 ? 18 : j === 0 ? -6 : 0)) }) }
const tb = document.querySelector('#tab tbody');
S.forEach((s, j) => { const k = s.ks, best = Object.keys(k).reduce((a, b) => k[a] < k[b] ? a : b), td = m => `<td class="${m === best ? 'win' : ''}">${k[m].toFixed(3)}</td>`;
  tb.insertAdjacentHTML('beforeend', `<tr><td>${NAMES[j]}</td><td>${s.n}</td><td>${(100 * s.small).toFixed(1)}%</td>${td('Poisson')}${td('GOE')}${td('GUE')}</tr>`) });
let charts = function () { hist(); nv() }; charts(); addEventListener('resize', charts);

// ---- binary + words ----
let bs = 2; const bsel = B('bsel');
NAMES.forEach((n, j) => { const b = document.createElement('button'); b.textContent = n; b.setAttribute('aria-pressed', j === bs); b.onclick = () => { bs = j; [...bsel.children].forEach((c, k) => c.setAttribute('aria-pressed', k === j)); bin() }; bsel.appendChild(b) });
let bin = function () { const d = B2[bs], col = '#' + new THREE.Color(COLS[bs]).getHexString();
  { const [x, W, Hh] = ctx('bits'), n = d.bits.length, per = Math.ceil(n / 3), cw = (W - 20) / per, ch = (Hh - 20) / 3;
    for (let i = 0; i < n; i++) { const r = Math.floor(i / per), c = i % per; x.fillStyle = d.bits[i] === '1' ? col : '#1d3328'; x.fillRect(10 + c * cw, 10 + r * ch, Math.max(1, cw - 1), ch - 4) } }
  { const [x, W, Hh] = ctx('w3'), ks = Object.keys(d.w3), mx = Math.max(...ks.map(k => Math.max(...d.w3[k]))) * 1.1, bw = (W - 60) / ks.length, Y = v => Hh - 30 - v / mx * (Hh - 50);
    x.font = '13px ui-monospace,monospace'; ks.forEach((k, i) => { const [o, e] = d.w3[k], x0 = 40 + i * bw;
      x.fillStyle = col; x.fillRect(x0 + 6, Y(o), bw * 0.5, Hh - 30 - Y(o)); x.strokeStyle = '#eef3ee'; x.lineWidth = 1.5; x.strokeRect(x0 + 6 + bw * 0.25, Y(e), bw * 0.5, Hh - 30 - Y(e));
      x.fillStyle = '#9db3a6'; x.fillText(k, x0 + bw * 0.25, Hh - 10) }) }
  let t = d.text, h = t; d.found.slice().sort((a, b) => b.length - a.length).forEach(w => { const i = h.toLowerCase().indexOf(w); if (i >= 0 && !h.slice(0, i).includes('<mark')) { h = h.slice(0, i) + '<mark style="background:#ffd166;color:#04121f">' + h.slice(i, i + w.length) + '</mark>' + h.slice(i + w.length) } });
  B('txt').innerHTML = h;
  B('wfound').textContent = (d.found.length ? `Words found: ${d.found.join(', ')}. ` : 'No English words found. ') + `Shuffled versions of the same bits give ${d.cm} words on average; ${Math.round(d.cp * 100)}% of shuffles give at least as many. ` + (d.cp > 0.05 ? 'So these words are chance.' : 'More than usual, but this is the random ladder: chance can do that too.') }
const oldCharts = charts; charts = function () { oldCharts(); bin() }; bin();

// ---- I Ching ----
function hexBits(k) { for (let x = 0; x < 64; x++) { const b = []; for (let i = 0; i < 6; i++) b.push((x >> i) & 1); if (HEX[x] === k) return b } }
const TRI = {'111': 'Qian', '110': 'Dui', '101': 'Li', '100': 'Zhen', '011': 'Xun', '010': 'Kan', '001': 'Gen', '000': 'Kun'}, ORD = ['Qian', 'Zhen', 'Kan', 'Gen', 'Kun', 'Xun', 'Li', 'Dui'];
const KW = {Qian: [1,25,6,33,12,44,13,10], Zhen: [34,51,40,62,16,32,55,54], Kan: [5,3,29,39,8,48,63,60], Gen: [26,27,4,52,23,18,22,41], Kun: [11,24,7,15,2,46,36,19], Xun: [9,42,59,53,20,57,37,61], Li: [14,21,64,56,35,50,30,38], Dui: [43,17,47,31,45,28,49,58]};
const HEX = []; for (let x = 0; x < 64; x++) { const b = []; for (let i = 0; i < 6; i++) b.push((x >> i) & 1); HEX[x] = KW[TRI[b.slice(3).join('')]][ORD.indexOf(TRI[b.slice(0, 3).join('')])] }
function glyph(b, col) { const c = document.createElement('canvas'); c.width = 60; c.height = 60; const x = c.getContext('2d'); x.fillStyle = col;
  for (let i = 0; i < 6; i++) { const y = 52 - i * 9; if (b[i]) x.fillRect(6, y, 48, 6); else { x.fillRect(6, y, 20, 6); x.fillRect(34, y, 20, 6) } } c.style.width = '44px'; return c }
function iching() { const s = IC.sets[bs], col = '#' + new THREE.Color(COLS[bs]).getHexString(), box = B('hexs'); box.innerHTML = '';
  s.seq.forEach(k => { const d = document.createElement('div'); d.style.cssText = 'background:#0d1a14;border-radius:10px;padding:8px;text-align:center'; const nm = IC.names[k - 1], sp = nm.indexOf(' ');
    d.appendChild(glyph(hexBits(k), col)); d.insertAdjacentHTML('beforeend', `<div style="font-size:24px;line-height:1.2">${nm.slice(0, sp)}</div><div class="note" style="font-size:12px;line-height:1.25">${k}. ${nm.slice(sp + 1)}</div>`); box.appendChild(d) });
  const diff = k => s.obs[k] - s.exp[k], ks = Array.from({length: 64}, (_, i) => i + 1).sort((a, b) => diff(b) - diff(a)), f = k => `${IC.names[k - 1]} (${s.obs[k]} times, chance ${s.exp[k]})`;
  B('hexnote').textContent = `Reading every 6-bit window: most above chance ${ks.slice(0, 3).map(f).join(', ')}. Most below chance: ${ks.slice(-3).reverse().map(f).join(', ')}.` + (bs === 2 ? ' The zeros favour hexagrams whose lines keep switching and never show Receptive, Return or Splitting Apart, which are mostly broken lines in a row: that is the same push-apart grammar, now in Chinese.' : '') }
const oldBin = bin; bin = function () { oldBin(); iching() }; iching();

// ---- survivors ----
function svCards(list, id, col) { const box = B(id); list.forEach(d => { const o = d.obs.reduce((a, b) => a + b, 0), e = d.exp.reduce((a, b) => a + b, 0), sp = d.name.indexOf(' ');
  const c = document.createElement('div'); c.style.cssText = 'background:#0d1a14;border-radius:10px;padding:8px;text-align:center'; c.appendChild(glyph(hexBits(d.k), col));
  c.insertAdjacentHTML('beforeend', `<div style="font-size:24px;line-height:1.2">${d.name.slice(0, sp)}</div><div style="font-size:13px;line-height:1.25">${d.k}. ${d.name.slice(sp + 1)}</div><div class="note" style="font-size:12px">${o} times, chance ${e.toFixed(0)}</div>`); box.appendChild(c) }) }
svCards(SV.zeros.up, 'svup', '#ffd166'); svCards(SV.zeros.dn, 'svdn', '#9aa7a0');

// ---- primes vs zeros scatter, with curves between every pair and a line through them ----
let pweb = true, pfit = true, pT0 = performance.now();
const FIT = (() => { const xs = PH.zz.slice(1), ys = PH.pz.slice(1), n = xs.length, mx = xs.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
  let sxy = 0, sxx = 0, syy = 0; for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; syy += (ys[i] - my) ** 2 }
  const m = sxy / sxx; return {m, c: my - m * mx, r: sxy / Math.sqrt(sxx * syy)} })();
function psc() { const [x, W, Hh] = ctx('psc'), ups = new Set(SV.zeros.up.map(d => d.k)), dns = new Set(SV.zeros.dn.map(d => d.k));
  const zx = PH.zz.slice(1), py = PH.pz.slice(1), ax = Math.max(...zx.map(Math.abs)) * 1.1, ay = Math.max(...py.map(Math.abs)) * 1.1;
  const X = v => 50 + (v + ax) / (2 * ax) * (W - 70), Y = v => 20 + (ay - v) / (2 * ay) * (Hh - 60), grp = k => ups.has(k) ? 1 : dns.has(k) ? 2 : 0;
  const prog = Math.min(1, (performance.now() - pT0) / 4000);
  x.strokeStyle = '#1f3a2d'; x.beginPath(); x.moveTo(X(0), 20); x.lineTo(X(0), Hh - 40); x.moveTo(50, Y(0)); x.lineTo(W - 20, Y(0)); x.stroke();
  if (pweb) { const P = []; for (let a = 1; a <= 64; a++) for (let b = a + 1; b <= 64; b++) P.push([a, b]); const nshow = Math.floor(P.length * prog);
    x.lineWidth = 0.6; for (let i = 0; i < nshow; i++) { const [a, b] = P[i], ga = grp(a), gb = grp(b), x1 = X(PH.zz[a]), y1 = Y(PH.pz[a]), x2 = X(PH.zz[b]), y2 = Y(PH.pz[b]);
      x.strokeStyle = ga === 1 && gb === 1 ? 'rgba(255,209,102,0.22)' : ga === 2 && gb === 2 ? 'rgba(170,180,175,0.2)' : 'rgba(88,183,255,0.07)';
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2, dx = x2 - x1, dy = y2 - y1; x.beginPath(); x.moveTo(x1, y1); x.quadraticCurveTo(mx - dy * 0.25, my + dx * 0.25, x2, y2); x.stroke() } }
  if (pfit && prog > 0.6) { const xa = -ax, xb = ax; x.strokeStyle = '#ff6a4d'; x.lineWidth = 3; x.setLineDash([]); x.beginPath(); x.moveTo(X(xa), Y(FIT.m * xa + FIT.c)); x.lineTo(X(xb), Y(FIT.m * xb + FIT.c)); x.stroke() }
  x.lineWidth = 1; x.fillStyle = '#9db3a6'; x.font = '12px Hanken Grotesk, sans-serif'; x.fillText('zeros avoid ←   → zeros favour', W / 2 - 80, Hh - 18); x.save(); x.translate(16, Hh / 2 + 60); x.rotate(-Math.PI / 2); x.fillText('primes avoid ←   → primes favour', 0, 0); x.restore();
  for (let k = 1; k <= 64; k++) { const g = grp(k); x.fillStyle = g === 1 ? '#ffd166' : g === 2 ? '#9aa7a0' : '#58b7ff'; x.beginPath(); x.arc(X(PH.zz[k]), Y(PH.pz[k]), 5, 0, 7); x.fill();
    if (Math.abs(PH.pz[k]) > 33 || Math.abs(PH.zz[k]) > 7.5) { const nm = IC.names[k - 1]; x.fillStyle = '#eef3ee'; x.fillText(nm.slice(0, nm.indexOf(' ')), X(PH.zz[k]) + 8, Y(PH.pz[k]) + 4) } }
  if (prog < 1) requestAnimationFrame(psc) }
B('pweb').onclick = e => { pweb = !pweb; e.target.setAttribute('aria-pressed', pweb); psc() };
B('pfit').onclick = e => { pfit = !pfit; e.target.setAttribute('aria-pressed', pfit); psc() };
B('pplay').onclick = () => { pT0 = performance.now(); psc() };
B('pnote').textContent = `The curves join every hexagram to every other one: 2,016 of them. Gold curves link two of the zeros' favourites, grey curves link two they avoid. The gold web sits together at the top right and the grey web at the bottom left; the two webs barely mix. The red line is the straight line that fits the dots best: it rises, so the more the zeros like a hexagram, the more the primes like it too. It explains about ${Math.round(FIT.r * FIT.r * 100)}% of the spread (match ${FIT.r.toFixed(2)}). Checked chunk by chunk (the primes split into 20 blocks): all 13 of the zeros' favourites are favoured by the primes in every block (one in 19 of 20), and 16 of the 19 they avoid are avoided in every block (one in 19 of 20). The other three (Modesty, Holding Together, The Army: one wide gap among tight ones) are neutral for the primes, at chance in about half the blocks; an earlier version of this page said Modesty flips, which was an over-confident error bar. Controls: fake primes built from the 6k±1 rule alone, and fake primes with no rule, do not reproduce the match (−0.47 and +0.21). Two differences that hold up: the primes' pattern is much weaker per gap (neighbouring prime gaps correlate at −0.035, the zeros at −0.45), and it fades as the primes grow (its strength drops by about 40% from the primes below 8 million to those near 200 million), while the zeros' pattern does not fade. Forward and backward read the same for both: a hexagram and its upside-down twin are equally common (checked block by block).`;
const oldBin2 = charts; charts = function () { oldBin2(); psc() }; psc();
