"""Hunting the one-offs in the zeros (Jason Viera Sr.'s breadcrumbs). Pre-registered plan: notes/2026-12-26-afternoon.md (16:20 ET).
Gap events on 22,491 zeros to 20,000 (re-polished by Riemann-Siegel); precision events on the 1,500 high-precision zeros."""
import numpy as np, json, math
from math import pi
rng = np.random.default_rng(26)
def theta(t): t = np.asarray(t, float); return t/2*np.log(t/(2*pi)) - t/2 - pi/8 + 1/(48*t) + 7/(5760*t**3)
def C0(p): return np.cos(2*pi*(p*p - p - 1/16))/np.cos(2*pi*p)
def C1(p, h=1e-3): return -((C0(p+2*h) - 2*C0(p+h) + 2*C0(p-h) - C0(p-2*h))/(2*h**3))/(96*pi**2)
def Z(t):
    t = np.atleast_1d(np.asarray(t, float)); tau = np.sqrt(t/(2*pi)); N = np.floor(tau).astype(int); p = tau - N
    out = np.zeros_like(t); th = theta(t)
    for n in range(1, N.max()+1):
        m = N >= n; out[m] += 2*np.cos(th[m] - t[m]*math.log(n))/math.sqrt(n)
    return out + (-1.0)**(N-1)*tau**-0.5*(C0(p) + C1(p)/tau)
# ---- zero table
hi = np.load('data/zeros1500.npy'); raw = np.load('facets/halo/zeta_zeros_20000.npy')
up = raw[raw > hi[-1] + 0.3]
lo_b = np.r_[(up[0] + hi[-1])/2, (up[:-1] + up[1:])/2]; hi_b = np.r_[(up[:-1] + up[1:])/2, up[-1] + 0.05]
flo, fhi = Z(lo_b), Z(hi_b); good = np.sign(flo) != np.sign(fhi)
a, b, fa = lo_b.copy(), hi_b.copy(), flo.copy()
for _ in range(48):
    m = (a + b)/2; fm = Z(m); same = np.sign(fm) == np.sign(fa)
    a = np.where(same, m, a); fa = np.where(same, fm, fa); b = np.where(same, b, m)
pol = np.where(good, (a + b)/2, up)
z = np.r_[hi, pol]; z.sort()
info = dict(n_zeros=len(z), polished=int(good.sum()), not_bracketed=int((~good).sum()), max_shift=float(np.abs(pol - up).max()),
            count_check=float(theta(z[-1])/pi + 1 - len(z)))
print('table', info, flush=True)
x = theta(z)/pi + 1; g = np.diff(x)
# ---- GUE null (beta=2 tridiagonal, bulk, unfolded by the semicircle)
def gue_gaps(total, n=1500):
    out = []
    while sum(map(len, out)) < total:
        d = rng.normal(0, np.sqrt(2), n); o = np.sqrt(rng.chisquare(2*np.arange(n-1, 0, -1)))
        from scipy.linalg import eigh_tridiagonal
        ev = eigh_tridiagonal(d/np.sqrt(2), o/np.sqrt(2), eigvals_only=True)/np.sqrt(4*n)  # semicircle on [-1,1]
        ev = ev[(ev > -0.6) & (ev < 0.6)]
        F = n*(ev*np.sqrt(1 - ev**2) + np.arcsin(ev))/pi  # integrated density
        out.append(np.diff(F))
    return np.concatenate(out)[:total]
def stats(gaps):
    return dict(min_gap=gaps.min(), max_gap=gaps.max(), n_below_01=int((gaps < 0.1).sum()),
                tight_triple=(gaps[:-1] + gaps[1:]).min())
S = stats(g); print('zeta', S, flush=True)
null = [stats(gue_gaps(len(g))) for _ in range(200)]
res = {'table': info, 'zeta': {k: float(v) for k, v in S.items()}, 'gap_events': {}}
for k in S:
    v = np.array([n[k] for n in null])
    if k in ('min_gap', 'tight_triple'): p = (1 + (v <= S[k]).sum())/(1 + len(v))
    elif k == 'max_gap': p = (1 + (v >= S[k]).sum())/(1 + len(v))
    else: p = 2*min((1 + (v >= S[k]).sum()), (1 + (v <= S[k]).sum()))/(1 + len(v))
    res['gap_events'][k] = dict(zeta=float(S[k]), gue_median=float(np.median(v)), gue_5_95=[float(np.percentile(v, 5)), float(np.percentile(v, 95))], p=float(min(p, 1)))
    print(k, res['gap_events'][k], flush=True)
i = int(np.argmin(g)); j = int(np.argmax(g)); t3 = int(np.argmin(g[:-1] + g[1:]))
res['where'] = dict(min_gap_at=[float(z[i]), float(z[i+1])], max_gap_at=[float(z[j]), float(z[j+1])], triple_at=[float(z[t3]), float(z[t3+1]), float(z[t3+2])],
                    near_collisions=[[float(z[k]), float(g[k])] for k in np.nonzero(g < 0.1)[0]])
# ---- calibration: Gram's law and Rosser's rule
n0 = int(np.ceil(theta(z[0])/pi)); gram_n = np.arange(-1, int(theta(z[-1])/pi))
from scipy.optimize import brentq
gp = np.array([brentq(lambda t: theta(t) - n*pi, 9, 21000) for n in gram_n])
cnt = np.histogram(z, gp)[0]  # zeros in [g_{n-1}, g_n)
bad = np.nonzero(cnt != 1)[0]
first_gram = dict(gram_index=int(gram_n[bad[0]+1]), interval=[float(gp[bad[0]]), float(gp[bad[0]+1])],
                  zero_number=int(np.searchsorted(z, gp[bad[0]+1])), n_failures=int(len(bad)))
# Rosser: Gram blocks (between consecutive "good" Gram points, (-1)^n Z(g_n) > 0) of length k must hold k zeros
Zg = Z(gp[gp > 400]); gn = gram_n[gp > 400]; goodg = ((-1.0)**gn*Zg) > 0
gi = np.nonzero(goodg)[0]; zz = z[z > 400]; ross = 0
for a_, b_ in zip(gi[:-1], gi[1:]):
    if np.sum((zz >= gp[gp > 400][a_]) & (zz < gp[gp > 400][b_])) != b_ - a_: ross += 1
res['calibration'] = dict(first_gram_failure=first_gram, rosser_failures_400_to_20000=ross,
                          lehmer_7005=[[float(z[k]), float(g[k])] for k in np.nonzero((z[:-1] > 7004) & (z[:-1] < 7006))[0]])
print('calibration', res['calibration'], flush=True)
# ---- precision events on the 1,500 precise zeros
h = hi
def primes(n): return [p for p in range(2, n+1) if all(p % q for q in range(2, int(p**.5)+1))]
Q = sorted({p**k for p in primes(100) for k in range(1, 7) if p**k <= 100})
def bonf(d, M): return 1 - (1 - 2*d)**M if d < 0.5 else 1.0
def jitter_null(fn, J=100):
    gaps = np.diff(h); vals = []
    for _ in range(J):
        hj = h + rng.uniform(-0.25, 0.25, len(h))*np.r_[gaps, gaps[-1]]
        vals.append(fn(hj)[0])
    return np.array(vals)
def P1(zs):
    f = np.outer(zs, np.log(Q))/(2*pi); d = np.abs(f - np.round(f)); k = np.unravel_index(np.argmin(d), d.shape)
    return d[k], dict(zero=float(zs[k[0]]), q=int(Q[k[1]]), value=float(f[k]))
def P2(zs):
    f = theta(zs)/pi; d = np.abs(f - np.round(f)); k = int(np.argmin(d)); return d[k], dict(zero=float(zs[k]), value=float(f[k]))
def P3(zs):
    f = zs/pi; d = np.abs(f - np.round(f)); k = int(np.argmin(d)); return d[k], dict(zero=float(zs[k]), value=float(f[k]))
def P4(zs):
    d = np.abs(zs - np.round(zs)); k = int(np.argmin(d)); return d[k], dict(zero=float(zs[k]))
from fractions import Fraction
rats = sorted({Fraction(a, b) for b in range(1, 13) for a in range(1, 13) if a < b})
R = np.array([float(r) for r in rats]); Rgap = np.diff(np.r_[0, R, 1])
def P5(zs):
    s = zs[:200]; best = (1, None)
    for n in range(len(s)):
        r = s[n]/s[n+1:]  # < 1
        if len(r) == 0: continue
        idx = np.clip(np.searchsorted(R, r), 1, len(R)-1)
        for off in (idx-1, idx):
            d = np.abs(r - R[off]); w = (Rgap[off] + Rgap[off+1])/2   # local spacing of the rationals
            dd = d/w; k = int(np.argmin(dd))
            if dd[k] < best[0]: best = (dd[k], dict(n=n+1, m=int(n+2+k), ratio=str(rats[off[k]]), value=float(r[k])))
    return best
pre = {'P1': (P1, len(h)*len(Q)), 'P2': (P2, len(h)), 'P3': (P3, len(h)), 'P4': (P4, len(h)), 'P5': (P5, 200*199//2)}
res['precision_events'] = {}
for k, (fn, M) in pre.items():
    d, where = fn(h); nullv = jitter_null(fn, 100 if k != 'P5' else 30)
    p_unif = bonf(d, M); p_jit = (1 + (nullv <= d).sum())/(1 + len(nullv))
    res['precision_events'][k] = dict(closest=float(d), where=where, tests=M, p_uniform=float(p_unif), p_jitter=float(p_jit),
                                      jitter_median=float(np.median(nullv)))
    print(k, res['precision_events'][k], flush=True)
json.dump(res, open('experiments/oneoffs.json', 'w'), indent=1, default=float)
