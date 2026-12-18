"""Proof route for the split case (2026-12-18). Split label j: new slices U_a = T_a + T_j (XOR) for the two kept labels a.
Every cell (a, r) of supp U comes from EXACTLY one cell of supp T: (a, r) if T_a(r) = 1, else (j, r). This gives a canonical
map phi: supp U -> supp T (keeps the rest r, relabels site 1). Push the optimal P' on supp U forward: P = phi_* P'.
Question: is value_T(phi_* P') >= Hc(supp U)? If yes for the lightest label, the proof reduces to this push-forward inequality.
Also records which j pass the push-forward test."""
import itertools, numpy as np, json, sys
from scipy.optimize import minimize
w = np.array([0.5, 0.5, 0.5])
H = lambda p: -np.sum(p[p > 1e-300] * np.log2(p[p > 1e-300]))
def value(S, P):
    tot = 0.0; HP = H(P)
    for v in range(3):
        a = {}; b = {}
        for i, c in enumerate(S):
            a[c[v]] = a.get(c[v], 0) + P[i]; k = tuple(c[t] for t in range(3) if t != v); b[k] = b.get(k, 0) + P[i]
        tot += w[v] * (H(np.array(list(a.values()))) + H(np.array(list(b.values()))) - HP)
    return tot
cache = {}
def Hc(S):
    S = tuple(sorted(S))
    if S in cache: return cache[S]
    n = len(S)
    if n <= 1: cache[S] = (0.0, np.ones(n)); return cache[S]
    f = lambda x: -value(S, np.exp(x - x.max()) / np.exp(x - x.max()).sum())
    rng = np.random.default_rng(n); best = (-1, None)
    for r in range(6):
        res = minimize(f, np.zeros(n) if r == 0 else rng.normal(scale=2, size=n), method="L-BFGS-B")
        if -res.fun > best[0]: e = np.exp(res.x - res.x.max()); best = (-res.fun, e / e.sum())
    cache[S] = best; return best
st = {"T": 0, "push_ok_light": 0, "push_ok_any": 0, "push_ok_all": 0, "bound_ok_light": 0}
fails = []
for bits in range(1, 2 ** 12):
    T = np.zeros((3, 2, 2), int)
    for k, c in enumerate(itertools.product(range(3), range(2), range(2))): T[c] = (bits >> k) & 1
    S = [c for c in itertools.product(range(3), range(2), range(2)) if T[c]]
    h0, P = Hc(S); wt = np.zeros(3)
    for i, c in enumerate(S): wt[c[0]] += P[i]
    res = []
    for j in range(3):
        keep = [a for a in range(3) if a != j]
        US = [(ai, r0, r1) for ai, a in enumerate(keep) for r0 in range(2) for r1 in range(2) if (T[a, r0, r1] + T[j, r0, r1]) % 2]
        if not US: res.append((True, True)); continue
        hu, Pu = Hc(US); push = {}
        for i, (ai, r0, r1) in enumerate(US):
            src = (keep[ai], r0, r1) if T[keep[ai], r0, r1] else (j, r0, r1)
            push[src] = push.get(src, 0) + Pu[i]
        Sp = list(push); vp = value(Sp, np.array([push[c] for c in Sp]))
        res.append((vp >= hu - 1e-5, hu <= h0 + 1e-5))
    st["T"] += 1
    light = [j for j in range(3) if wt[j] <= wt.min() + 1e-4]
    pl = any(res[j][0] for j in light); st["push_ok_light"] += pl
    st["push_ok_any"] += any(r[0] for r in res); st["push_ok_all"] += all(r[0] for r in res)
    st["bound_ok_light"] += any(res[j][1] for j in light)
    if not pl: fails.append((bits, wt.round(3).tolist(), [list(r) for r in res]))
    if bits % 1024 == 0: print(bits, st, flush=True)
print("DONE", st); print("first push failures (light):", fails[:6])
json.dump({"stats": st, "push_fail_light": [[int(f[0]), f[1], f[2]] for f in fails[:200]]}, open("lemmaE_push.json", "w"), default=bool)
