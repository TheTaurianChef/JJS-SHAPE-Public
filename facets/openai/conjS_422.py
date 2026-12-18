"""Conjecture S stress test at 4x2x2 (2026-12-18). Exhaustive over orbits (S4 x S2 x S2) of supports in [4]x[2]x[2].
For K = all four labels and for every 3-subset K: is min_j Hc(Umax_K(j)) <= Hc(S)? Also: does the lightest label under the
optimiser's P always work? Equal weights. Numerical Hc."""
import itertools, json, numpy as np, time
exec(open("lemmaE_push.py").read().split("st = {")[0])
k = 4; cells = list(itertools.product(range(k), range(2), range(2))); idx = {c: i for i, c in enumerate(cells)}
G = [(p, q, r) for p in itertools.permutations(range(k)) for q in itertools.permutations(range(2)) for r in itertools.permutations(range(2))]
canon = lambda b: min(sum(1 << idx[(p[c[0]], q[c[1]], r[c[2]])] for c in cells if (b >> idx[c]) & 1) for p, q, r in G)
t0 = time.time(); orbs = sorted({canon(b) for b in range(1, 1 << 16)}); print(len(orbs), "orbits", round(time.time() - t0), "s", flush=True)
def umax(S, K, j):
    T = set(S); out = set(); lab = [x for x in range(k) if x != j]
    for c in S:
        if c[0] != j: out.add((lab.index(c[0]),) + c[1:])
        else:
            for a in K:
                if a != j: out.add((lab.index(a),) + c[1:])
    return sorted(out)
res = dict(full=[0, 0], sub=[0, 0], light_full=[0, 0]); fails = []
for n, b in enumerate(orbs):
    S = [c for c in cells if (b >> idx[c]) & 1]; hT, P = Hc(S)
    wt = np.zeros(k)
    for i, c in enumerate(S): wt[c[0]] += P[i]
    for K in [tuple(range(k))] + list(itertools.combinations(range(k), 3)):
        hs = {j: Hc(umax(S, K, j))[0] for j in K}; ok = min(hs.values()) <= hT + 1e-6
        key = "full" if len(K) == k else "sub"; res[key][0 if ok else 1] += 1
        if not ok: fails.append(dict(S=S, K=K, hT=hT, hs=hs))
        if len(K) == k:
            jl = min(K, key=lambda x: wt[x]); res["light_full"][0 if hs[jl] <= hT + 1e-6 else 1] += 1
    if n % 200 == 0: print(n, res, round(time.time() - t0), "s", flush=True)
print("FINAL", res, "| fails:", len(fails))
json.dump(dict(res=res, fails=fails[:50]), open("conjS_422.json", "w"))
