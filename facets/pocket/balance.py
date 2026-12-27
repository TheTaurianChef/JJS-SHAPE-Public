"""Which primes cancel which piece of the background? (Jason Viera Sr. & Claude, 27 Dec 2026)
Split the ACLG window form E (as built in facets/aclg/hp.py) exactly into
  E = E_pole + E_arch + sum_n E_n   (n = prime powers <= l^2),
then measure, for the high-precision ground state v, each piece's share of the balance and its spread over Fourier bands.
Usage: python3 balance.py L2   (13 or 29; uses facets/aclg/hp_vec_L2.txt and the matching N, precision)."""
import sys, json, math, time
import mpmath as mp
from flint import arb, arb_mat, ctx
import mpmath.calculus.quadrature as Q

l2 = int(sys.argv[1])
meta = json.load(open(f'facets/aclg/hp_{l2}.json'))
N, PREC = meta['N'], meta['prec']
ctx.prec = PREC; mp.mp.prec = PREC
L = mp.log(l2)
t0 = time.time()
# ---- same quadrature and kernels as hp.py
PIECES = max(100, 2 * N)
gl = Q.GaussLegendre(mp.mp); nodes = gl.calc_nodes(6, PREC)
Y = []; W = []; h = L / PIECES
for k in range(PIECES):
    a = k * h
    for (x, w) in nodes:
        Y.append(a + h * (x + 1) / 2); W.append(w * h / 2)
Ya = [arb(mp.nstr(y, PREC // 3)) for y in Y]; Wa = [arb(mp.nstr(w, PREC // 3)) for w in W]
La = arb(mp.nstr(L, PREC // 3))
kk = [y.exp().sqrt() / (y.exp() - (-y).exp()) for y in Ya]
ch = [2 * (y / 2).cosh() for y in Ya]
em = [2 * (-y / 2).exp() for y in Ya]
P = [p for p in range(2, l2 + 1) if all(p % q for q in range(2, int(p ** .5) + 1))]
pts = []   # (n, p, y_n, a_n)
for p in P:
    m = 1
    while p ** m <= l2:
        pts.append((p ** m, p, m * arb(p).log(), arb(p).log() * arb(p) ** arb(-m / 2))); m += 1
twopi = 2 * arb.pi()
theta = [twopi * y / La for y in Ya]
c1 = [t.cos() for t in theta]; s1 = [t.sin() for t in theta]
cn = [arb(1)] * len(Ya); sn = [arb(0)] * len(Ya)
WR0 = (arb(4) * arb.pi()).log() + arb(mp.nstr(mp.euler, PREC // 3)) - 2 * ((-La).exp()).atanh()
comps = ['pole', 'arch'] + [str(n) for n, _, _, _ in pts]
S = {c: [arb(0)] * (N + 1) for c in comps}; D = {c: [arb(0)] * (N + 1) for c in comps}
for n in range(N + 1):
    if n > 0:
        cn, sn = [c * a - s * b for c, s, a, b in zip(cn, sn, c1, s1)], [s * a + c * b for c, s, a, b in zip(cn, sn, c1, s1)]
    Ip = arb(0); Ia = arb(0)
    for w, c_, k_, s in zip(Wa, ch, kk, sn): Ip += w * c_ * s; Ia += w * k_ * s
    S['pole'][n] = Ip; S['arch'][n] = -Ia
    t = [2 * (1 - y / La) * c for y, c in zip(Ya, cn)]
    I1 = arb(0); I2 = arb(0)
    for w, tt, c_, e_, k_ in zip(Wa, t, ch, em, kk): I1 += w * tt * c_; I2 += w * (tt - e_) * k_
    D['pole'][n] = I1; D['arch'][n] = -(WR0 + I2)
    for (nn, p, yp, a) in pts:
        S[str(nn)][n] = -a * (twopi * n * yp / La).sin()
        D[str(nn)][n] = -a * 2 * (1 - yp / La) * (twopi * n * yp / La).cos()
print(f'l^2={l2} N={N} prec={PREC}: pieces built ({time.time() - t0:.0f}s)', flush=True)
r2 = arb(2).sqrt()
def build(Sx, Dx):
    def Qc(n, m):
        if n == m: return Dx[abs(n)]
        Sn = Sx[n] if n >= 0 else -Sx[-n]; Sm = Sx[m] if m >= 0 else -Sx[-m]
        return (Sn - Sm) / (arb.pi() * (m - n))
    E = arb_mat(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(N + 1):
            if i == 0 and j == 0: E[i, j] = Qc(0, 0)
            elif i == 0: E[i, j] = (Qc(0, j) + Qc(0, -j)) / r2
            elif j == 0: E[i, j] = (Qc(i, 0) + Qc(-i, 0)) / r2
            else: E[i, j] = (Qc(i, j) + Qc(i, -j) + Qc(-i, j) + Qc(-i, -j)) / 2
    return arb_mat([[E[i, j].mid() for j in range(N + 1)] for i in range(N + 1)])
EC = {c: build(S[c], D[c]) for c in comps}
Etot = EC['pole']
for c in comps[1:]: Etot = Etot + EC[c]
v = arb_mat([[arb(s)] for s in open(f'facets/aclg/hp_vec_{l2}.txt').read().split()])
assert v.nrows() == N + 1
def qf(M, x): return (x.transpose() * M * x)[0, 0].mid()
lam = qf(Etot, v)
vals = {c: qf(EC[c], v) for c in comps}
B = vals['pole'] + vals['arch']
tot = sum((vals[c] for c in comps), arb(0))
print(f'v.E.v = {lam.str(6, radius=False)}  (stored lambda {meta["lam"][:12]})  sum of pieces = {tot.str(6, radius=False)}', flush=True)
print(f'background B = {B.str(12, radius=False)}  (pole {vals["pole"].str(10, radius=False)}, arch {vals["arch"].str(10, radius=False)})')
out = dict(l2=l2, N=N, prec=PREC, lam=lam.str(20, radius=False), B=float(B), pole=float(vals['pole']), arch=float(vals['arch']),
           shares={}, weights={}, bands={}, higher={})
for (nn, p, yp, a) in pts:
    sh = float(-vals[str(nn)] / B)
    out['shares'][str(nn)] = sh; out['weights'][str(nn)] = float(a)
    print(f'  n={nn:3d} (p={p}): share {sh:8.4f}   weight log p/sqrt n = {float(a):.4f}   share/weight {sh / float(a):.4f}')
# ---- per-band contributions v_j (E_c v)_j
for c in comps:
    Ev = EC[c] * v
    out['bands'][c] = [float((v[j, 0] * Ev[j, 0]).mid()) for j in range(N + 1)]
# ---- higher eigenvectors: lowest few of E by block inverse iteration in arb (mid-point arithmetic), then Rayleigh-Ritz
t1 = time.time(); K = 7
import random; random.seed(1)
X = arb_mat([[arb(random.uniform(-1, 1)) for _ in range(K)] for _ in range(N + 1)])
def orth(M):  # Gram-Schmidt on columns, mid-points only
    cols = [[M[i, k] for i in range(N + 1)] for k in range(M.ncols())]; outc = []
    for c in cols:
        for q in outc:
            d = sum((a * b for a, b in zip(c, q)), arb(0)).mid(); c = [(a - d * b).mid() for a, b in zip(c, q)]
        nr = sum((a * a for a in c), arb(0)).sqrt().mid(); outc.append([(a / nr).mid() for a in c])
    return arb_mat([[outc[k][i] for k in range(len(outc))] for i in range(N + 1)])
X = orth(X)
for it in range(8):
    X = Etot.solve(X, algorithm="approx"); X = arb_mat([[X[i, k].mid() for k in range(K)] for i in range(N + 1)]); X = orth(X)
Hs = X.transpose() * Etot * X
mp.mp.prec = PREC
Hm = mp.matrix([[mp.mpf(Hs[i, j].mid().str(PREC // 3 - 5, radius=False)) for j in range(K)] for i in range(K)])
ev, Ur = mp.eigsy(Hm)
order = sorted(range(K), key=lambda k: ev[k])
print(f'block inverse iteration + Ritz {time.time() - t1:.0f}s; lowest eigenvalues: ' + ', '.join(mp.nstr(ev[k], 4) for k in order[:6]), flush=True)
Ua = arb_mat([[arb(mp.nstr(Ur[i, k], PREC // 3 - 5)) for k in range(K)] for i in range(K)])
Vr = X * Ua
for r, k in enumerate(order[:5]):
    u = arb_mat([[Vr[i, k].mid()] for i in range(N + 1)])
    vb = {c: float(qf(EC[c], u)) for c in comps}
    Bu = vb['pole'] + vb['arch']
    out['higher'][str(r)] = dict(eig=mp.nstr(ev[k], 6), B=Bu, shares={c: -vb[c] / Bu for c in comps[2:]},
                                 closure=float(sum(vb.values()) - float(mp.mpf(ev[k]))))
    print(f'  eigvec {r} (eig {mp.nstr(ev[k], 4)}): B={Bu:.4f}  shares ' + ' '.join(f'{c}:{-vb[c] / Bu:.3f}' for c in comps[2:] if abs(vb[c] / Bu) > 1e-4))
json.dump(out, open(f'experiments/balance_{l2}.json', 'w'), indent=1)
print(f'done ({time.time() - t0:.0f}s)')
