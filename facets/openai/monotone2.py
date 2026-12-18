"""Harder attack on property 1: arbitrary site geometry and field F_q (q prime), 2x2x2 tensors.
Hm(T) = min over the GL(2,F_q)^3 orbit of T of Hc(support), orbits found by union-find with generators.
Exhaustive over all maps when q = 2; random maps (and all maps for orbit reps up to a cap) when q = 3.
Usage: python3 monotone2.py q x2 y2 [samples]   (sites (0,0), (1,0), (x2,y2))"""
import sys, itertools, math, numpy as np
from scipy.optimize import minimize
q = int(sys.argv[1]); site3 = (float(sys.argv[2]), float(sys.argv[3])); NS = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
pos = np.array([(0, 0), (1, 0), site3]); w = np.zeros(3); n = 3600
for th in np.linspace(0, math.pi, n, endpoint=False):
    pr = pos @ np.array([math.cos(th), math.sin(th)]); o = np.argsort(pr)
    w[o[0]] += pr[o[1]] - pr[o[0]]; w[o[2]] += pr[o[2]] - pr[o[1]]
w *= 0.5 * math.pi / n
cells = list(itertools.product(range(2), repeat=3))
def score(P, S):
    tot = 0.0; h = lambda a: -sum(x * math.log2(x) for x in a if x > 1e-15)
    for v in range(3):
        pv = {}; pr = {}
        for p, c in zip(P, S):
            pv[c[v]] = pv.get(c[v], 0) + p; r = tuple(c[k] for k in range(3) if k != v); pr[r] = pr.get(r, 0) + p
        tot += w[v] * (h(pv.values()) + h(pr.values()) - h(P))
    return tot
cache = {}
def Hc(S):
    S = tuple(sorted(S))
    if S in cache: return cache[S]
    if len(S) <= 1: cache[S] = 0.0; return 0.0
    best = 0.0; rng = np.random.default_rng(len(S))
    for r in range(12):
        x0 = rng.normal(size=len(S)) if r else np.zeros(len(S))
        f = lambda x: -score(np.exp(x - x.max()) / np.exp(x - x.max()).sum(), S)
        best = max(best, -minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000}).fun)
    cache[S] = best; return best
def apply(T, A):
    out = np.einsum('ai,bj,ck,ijk->abc', A[0], A[1], A[2], T) % q
    return out
enc = lambda T: int(sum(int(v) * q ** k for k, v in enumerate(T.flatten())))
def dec(c):
    return np.array([(c // q ** k) % q for k in range(8)]).reshape(2, 2, 2)
mats = [np.array(m).reshape(2, 2) for m in itertools.product(range(q), repeat=4)]
GL = [m for m in mats if (m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) % q]
gens = [m for m in GL if not np.array_equal(m, np.eye(2, dtype=int))][:6]
I2 = np.eye(2, dtype=int)
N = q ** 8; parent = list(range(N))
def find(a):
    while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
    return a
for c in range(N):
    T = dec(c)
    for s in range(3):
        for g in gens:
            A = [I2, I2, I2]; A[s] = g; d = enc(apply(T, A)); ra, rb = find(c), find(d)
            if ra != rb: parent[ra] = rb
orb = {}
for c in range(N): orb.setdefault(find(c), []).append(c)
supp = lambda T: [cl for cl in cells if T[cl] % q]
Hm_orb = {r: min(Hc(supp(dec(c))) for c in mem) for r, mem in orb.items()}
Hm = lambda c: Hm_orb[find(c)]
print(f"q={q}, sites {pos.tolist()}, cut weights {np.round(w,4)}; {N} tensors in {len(orb)} orbits; {len(cache)} supports priced")
rng = np.random.default_rng(7); viol = []; checked = 0
reps = list(orb)
for r in reps:
    T = dec(r); h0 = Hm(r)
    if q == 2: maps = itertools.product(mats, repeat=3)
    else: maps = ([mats[i] for i in rng.integers(0, len(mats), 3)] for _ in range(NS))
    for A in maps:
        d = Hm(enc(apply(T, list(A)))) - h0; checked += 1
        if d > 1e-6: viol.append((d, r))
print(f"checked {checked} (orbit rep, map) pairs: {len(viol)} violations" + (f"; worst +{max(viol)[0]:.4f}" if viol else ""))
print("orbit prices:", sorted(set(round(v, 3) for v in Hm_orb.values())))
