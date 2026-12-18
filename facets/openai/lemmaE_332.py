"""Lightest-label rule at a bigger size (2026-12-18): 3x3x2 tensors over F_2, equal cut weights. Split site 0 (dim 3 -> 2) with the
split maps (columns = the three nonzero vectors of F_2^2); the price depends only on which label j splits. After the split, U is
2x3x2, so the capacity ceiling is (1/2)(1 + log2 3 + 1) = 1.79 (not 1.5): the ceiling settles less here.
Random sample (support density drawn per tensor). Usage: python3 lemmaE_332.py SEED COUNT"""
import itertools, numpy as np, json, sys, math
exec(open("lemmaE_push.py").read().split("st = {")[0])
dims = (3, 3, 2); cells = list(itertools.product(*[range(d) for d in dims]))
seed, count = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed)
ceil = 0.5 * (1 + math.log2(3) + 1)
st = {"tensors": 0, "light_ok": 0, "heavy_ok": 0, "best_ok": 0, "above_ceiling": 0, "light_ok_below_ceiling": 0, "below_ceiling": 0}
fails = []
for t in range(count):
    dens = rng.uniform(0.12, 0.6); T = (rng.random(dims) < dens).astype(int)
    if not T.any(): continue
    S = [c for c in cells if T[c]]; h0, P = Hc(S); wt = np.zeros(3)
    for i, c in enumerate(S): wt[c[0]] += P[i]
    prices = []
    for j in range(3):
        keep = [a for a in range(3) if a != j]
        US = [(ai, b, c) for ai, a in enumerate(keep) for b in range(3) for c in range(2) if (T[a, b, c] + T[j, b, c]) % 2]
        prices.append(Hc(US)[0] if US else 0.0)
    prices = np.array(prices); ok = prices <= h0 + 1e-5
    light = [j for j in range(3) if wt[j] <= wt.min() + 1e-4]
    lok = any(ok[j] for j in light)
    st["tensors"] += 1; st["light_ok"] += lok; st["heavy_ok"] += bool(ok[int(np.argmax(wt))]); st["best_ok"] += bool(ok.any())
    if h0 >= ceil - 1e-9: st["above_ceiling"] += 1
    else: st["below_ceiling"] += 1; st["light_ok_below_ceiling"] += lok
    if not lok: fails.append(dict(T=T.flatten().tolist(), wt=wt.round(4).tolist(), prices=prices.round(4).tolist(), h0=round(h0, 4)))
    if (t + 1) % 100 == 0: print(t + 1, {k: int(v) for k, v in st.items()}, flush=True)
st = {k: int(v) for k, v in st.items()}; print("DONE", st)
json.dump({"stats": st, "fails": fails}, open(f"lemmaE_332_s{seed}.json", "w"))
