"""Can anything replace 2? (Jason Viera Sr. & Claude, 27 Dec 2026)
ACLG window form E = E_pole + E_arch + sum_n c_n E_n (prime powers n <= l^2), as in balance.py / hpN.py.
Variants remove or reweight pieces, or put a fake wheel (y = log q, weight log q / sqrt q) in 2's place.
Usage: python3 two.py L2 PREC   (M4: best lambda_min over free weights of the remaining pieces, concave max)"""
import sys, json, math, time
import numpy as np, mpmath as mp
from flint import arb, arb_mat, ctx
import mpmath.calculus.quadrature as Q
sys.path.insert(0, 'facets'); import zside
l2 = int(sys.argv[1]); PREC = int(sys.argv[2]); MODE = sys.argv[3] if len(sys.argv) > 3 else 'full'
meta = json.load(open(f'facets/aclg/hp_{l2}.json')); N = meta['N']
ctx.prec = PREC; mp.mp.prec = PREC
L = mp.log(l2); La = arb(mp.nstr(L, PREC // 3)); twopi = 2 * arb.pi(); r2 = arb(2).sqrt()
t0 = time.time()
# ---- background (pole + arch) by quadrature, once
PIECES = max(100, 2 * N); gl = Q.GaussLegendre(mp.mp); nodes = gl.calc_nodes(6, PREC)
Y = []; W = []; h = L / PIECES
for k in range(PIECES):
    a = k * h
    for (x, w) in nodes: Y.append(a + h * (x + 1) / 2); W.append(w * h / 2)
Ya = [arb(mp.nstr(y, PREC // 3)) for y in Y]; Wa = [arb(mp.nstr(w, PREC // 3)) for w in W]
kk = [y.exp().sqrt() / (y.exp() - (-y).exp()) for y in Ya]; ch = [2 * (y / 2).cosh() for y in Ya]; em = [2 * (-y / 2).exp() for y in Ya]
WR0 = (arb(4) * arb.pi()).log() + arb(mp.nstr(mp.euler, PREC // 3)) - 2 * ((-La).exp()).atanh()
theta = [twopi * y / La for y in Ya]; c1 = [t.cos() for t in theta]; s1 = [t.sin() for t in theta]
cn = [arb(1)] * len(Ya); sn = [arb(0)] * len(Ya)
SB = [arb(0)] * (N + 1); DB = [arb(0)] * (N + 1)
for n in range(N + 1):
    if n > 0: cn, sn = [c * a - s * b for c, s, a, b in zip(cn, sn, c1, s1)], [s * a + c * b for c, s, a, b in zip(cn, sn, c1, s1)]
    I = arb(0)
    for w, c_, k_, s in zip(Wa, ch, kk, sn): I += w * (c_ - k_) * s
    SB[n] = I
    t = [2 * (1 - y / La) * c for y, c in zip(Ya, cn)]; I1 = arb(0); I2 = arb(0)
    for w, tt, c_, e_, k_ in zip(Wa, t, ch, em, kk): I1 += w * tt * c_; I2 += w * (tt - e_) * k_
    DB[n] = I1 - (WR0 + I2)
print(f'l2={l2} N={N} prec={PREC}: background built ({time.time()-t0:.0f}s)', flush=True)
def piece(yp, a):   # S, D of one prime-power-like piece at log-position yp with weight a (enters with a minus sign)
    return ([-a * (twopi * n * yp / La).sin() for n in range(N + 1)], [-a * 2 * (1 - yp / La) * (twopi * n * yp / La).cos() for n in range(N + 1)])
P = [p for p in range(2, l2 + 1) if all(p % q for q in range(2, int(p ** .5) + 1))]
PP = {}
for p in P:
    m = 1
    while p ** m <= l2: PP[p ** m] = piece(m * arb(p).log(), arb(p).log() * arb(p) ** arb(-m / 2)); m += 1
def fake(q):
    qa = arb(mp.nstr(mp.mpf(q), PREC // 3)); return piece(qa.log(), qa.log() / qa.sqrt())
def assemble(coef, extra=()):
    S = list(SB); D = list(DB)
    for n, c in coef.items():
        if c == 0: continue
        ca = arb(mp.nstr(mp.mpf(c), PREC // 3)) if not isinstance(c, arb) else c
        Sp, Dp = PP[n]; S = [x + ca * y for x, y in zip(S, Sp)]; D = [x + ca * y for x, y in zip(D, Dp)]
    for Sp, Dp in extra: S = [x + y for x, y in zip(S, Sp)]; D = [x + y for x, y in zip(D, Dp)]
    def Qc(n, m):
        if n == m: return D[abs(n)]
        Sn = S[n] if n >= 0 else -S[-n]; Sm = S[m] if m >= 0 else -S[-m]
        return (Sn - Sm) / (arb.pi() * (m - n))
    E = arb_mat(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(N + 1):
            if i == 0 and j == 0: E[i, j] = Qc(0, 0)
            elif i == 0: E[i, j] = (Qc(0, j) + Qc(0, -j)) / r2
            elif j == 0: E[i, j] = (Qc(i, 0) + Qc(-i, 0)) / r2
            else: E[i, j] = (Qc(i, j) + Qc(i, -j) + Qc(-i, j) + Qc(-i, -j)) / 2
    return arb_mat([[E[i, j].mid() for j in range(N + 1)] for i in range(N + 1)])
def tonp(E): return np.array([[float(E[i, j]) for j in range(N + 1)] for i in range(N + 1)])
def norm(v): return sum((v[i, 0] ** 2 for i in range(v.nrows())), arb(0)).sqrt()
def ground(E, iters=40):
    x = arb_mat([[arb(1) / (i + 1)] for i in range(N + 1)])
    for it in range(iters):
        x = E.solve(x, nonstop=True, algorithm='approx'); x = arb_mat([[x[i, 0].mid()] for i in range(N + 1)]); x = x * (1 / norm(x))
    lam = (x.transpose() * E * x)[0, 0].mid()
    return lam, np.array([float(x[i, 0].mid()) for i in range(N + 1)])
Lf = float(L); wv = 2 * math.pi * np.arange(N + 1) / Lf
ZZ = np.array(zside.Z[:10])
def lock(v):
    def F(z):
        z = np.asarray(z, float)
        def Sx(om):
            d = z - om; sm = np.abs(d) < 1e-12; return np.where(sm, Lf, 2 * np.sin(d * Lf / 2) / np.where(sm, 1, d))
        tot = v[0] * Sx(0.0)
        for j in range(1, N + 1): tot = tot + (-1) ** j * v[j] / math.sqrt(2) * (Sx(wv[j]) + Sx(-wv[j]))
        return tot
    t = np.linspace(1, 52, 60000); f = F(t); s = np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    zz = t[s] - f[s] * (t[s + 1] - t[s]) / (f[s + 1] - f[s])
    for _ in range(6):
        hh = 1e-7; d = (F(zz + hh) - F(zz - hh)) / (2 * hh); zz = zz - F(zz) / np.where(d == 0, 1, d)
    if len(zz) == 0: return 0.0, 0
    err = np.array([np.min(np.abs(zz - g)) for g in ZZ]); gaps = np.r_[ZZ[1] - ZZ[0], (ZZ[2:] - ZZ[:-2]) / 2, ZZ[-1] - ZZ[-2]]
    return float(min(16, -math.log10(max(err[0], 1e-16)))), int(np.sum(err < 0.1 * gaps))
ones = {n: 1 for n in PP}
def without(*ns): c = dict(ones); [c.__setitem__(n, 0) for n in ns]; return c
pw2 = [n for n in PP if n in (2, 4, 8, 16, 32, 64)]; pw3 = [n for n in PP if n in (3, 9, 27, 81)]
R = {'l2': l2, 'N': N, 'prec': PREC}
from scipy.optimize import minimize
Bnp = tonp(assemble({}))
Pnp = {n: tonp(assemble({n: 1})) - Bnp for n in PP}
def fakenp(q): return tonp(assemble({}, [fake(q)])) - Bnp
def maxlam(pieces, start=None, ub=10.0):
    keys = list(pieces); M = [pieces[k] for k in keys]
    def f(c):
        E = Bnp + sum(ci * Mi for ci, Mi in zip(c, M)); w, U = np.linalg.eigh(E); u = U[:, 0]
        return -w[0], -np.array([u @ Mi @ u for Mi in M])
    best = None
    starts = [np.ones(len(M))] + [np.random.default_rng(k).uniform(0, 2, len(M)) for k in range(4)]
    if start is not None: starts = [np.array(start)] + starts
    for x0 in starts:
        r = minimize(f, x0, jac=True, method='L-BFGS-B', bounds=[(0, ub)] * len(M), options={'maxiter': 3000, 'ftol': 1e-15, 'gtol': 1e-12})
        if best is None or r.fun < best.fun: best = r
    return float(-best.fun), dict(zip(keys, best.x))
def lowest_lock(pieces, c):
    E = Bnp + sum(c[k] * pieces[k] for k in pieces); w, U = np.linalg.eigh(E); d, m = lock(U[:, 0] * np.sign(U[0, 0] or 1))
    return float(w[0]), d, m
cases = {}
allp = dict(Pnp); cases['all pieces (sanity)'] = allp
cases['without 2'] = {n: M for n, M in Pnp.items() if n != 2}
cases['without 2,4,8,16'] = {n: M for n, M in Pnp.items() if n not in pw2}
cases['without 4,8,16 (keep 2)'] = {n: M for n, M in Pnp.items() if not (n in pw2 and n != 2)}
cases['control: without 3'] = {n: M for n, M in Pnp.items() if n != 3}
for q in (1.9, 2.1, 2.5):
    d = {n: M for n, M in Pnp.items() if n != 2}; d['fake%.1f' % q] = fakenp(q); cases['without 2, fake wheel at %.1f' % q] = d
R['M4'] = {}
for name, pieces in cases.items():
    lam, c = maxlam(pieces); lw, dg, m = lowest_lock(pieces, c)
    R['M4'][name] = dict(max_lambda_min=lam, weights={str(k): float(v) for k, v in c.items()}, lock_digits=dg, matched10=m)
    top = ', '.join(f'{k}:{v:.2f}' for k, v in list(c.items())[:6])
    print(f'  {name:32s} best lambda_min {lam:+.3e}   lock at optimum {dg:4.1f} digits, {m}/10 zeros   weights {top}', flush=True)
json.dump(R, open(f'experiments/two_{l2}.json', 'w'), indent=1, default=float)
print('done', time.time() - t0, flush=True)
