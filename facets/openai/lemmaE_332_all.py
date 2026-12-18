"""EXHAUSTIVE lightest-label test, 3x3x2 over F_2, equal weights (2026-12-18). Prices are unchanged by relabeling inside each site
(S3 x S3 x S2, 72 maps; the split at site 0 just permutes which j splits), so one tensor per orbit is enough.
Usage: python3 lemmaE_332_all.py WORKER NWORKERS  (worker k takes orbit reps k, k+N, ...)"""
import itertools, numpy as np, json, sys, math
exec(open("lemmaE_push.py").read().split("st = {")[0])
dims = (3, 3, 2); cells = list(itertools.product(*[range(d) for d in dims])); pos = {c: i for i, c in enumerate(cells)}
masks = np.arange(1, 2 ** 18, dtype=np.int64); bitsm = ((masks[:, None] >> np.arange(18)) & 1).astype(np.int64)
canon = masks.copy()
for p0 in itertools.permutations(range(3)):
    for p1 in itertools.permutations(range(3)):
        for p2 in itertools.permutations(range(2)):
            src = [pos[(p0[a], p1[b], p2[c])] for (a, b, c) in cells]
            canon = np.minimum(canon, (bitsm[:, src] << np.arange(18)).sum(1))
reps = np.unique(canon); k, N = int(sys.argv[1]), int(sys.argv[2])
mine = reps[k::N]; print(f"{len(reps)} orbits; worker {k} takes {len(mine)}", flush=True)
ceil = 0.5 * (1 + math.log2(3) + 1)
st = {"orbits": 0, "light_ok": 0, "heavy_ok": 0, "best_ok": 0, "below_ceiling": 0, "light_ok_below": 0}; fails = []
for n, m in enumerate(mine):
    T = np.zeros(dims, int)
    for i, c in enumerate(cells): T[c] = (int(m) >> i) & 1
    S = [c for c in cells if T[c]]; h0, P = Hc(S); wt = np.zeros(3)
    for i, c in enumerate(S): wt[c[0]] += P[i]
    prices = []
    for j in range(3):
        keep = [a for a in range(3) if a != j]
        US = [(ai, b, c) for ai, a in enumerate(keep) for b in range(3) for c in range(2) if (T[a, b, c] + T[j, b, c]) % 2]
        prices.append(Hc(US)[0] if US else 0.0)
    prices = np.array(prices); ok = prices <= h0 + 1e-5
    light = [j for j in range(3) if wt[j] <= wt.min() + 1e-4]; lok = any(ok[j] for j in light)
    st["orbits"] += 1; st["light_ok"] += lok; st["heavy_ok"] += bool(ok[int(np.argmax(wt))]); st["best_ok"] += bool(ok.any())
    if h0 < ceil - 1e-9: st["below_ceiling"] += 1; st["light_ok_below"] += lok
    if not lok: fails.append(dict(mask=int(m), wt=wt.round(4).tolist(), prices=prices.round(4).tolist(), h0=round(h0, 4)))
    if (n + 1) % 250 == 0: print(n + 1, {a: int(b) for a, b in st.items()}, flush=True)
st = {a: int(b) for a, b in st.items()}; print("DONE", st)
json.dump({"stats": st, "fails": fails, "n_orbits_total": int(len(reps))}, open(f"lemmaE_332_all_w{k}.json", "w"))
