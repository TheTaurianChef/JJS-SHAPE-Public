"""Two-cell regions (2026-12-18). For each lightest-label, no-cancellation pair with |R_j| = 2 (42 pairs, lemmaE_region.json):
maximize value_U over P' CONSTRAINED to have Y' independent of the rest inside the split region (P'(y, r) = m(r) q(y) there).
If the constrained max equals Hc(U), some optimal P' does not copy, and the exact identity (GAIN >= 0, LOSS = 0) closes the case.
Also reports the region's shape (cells share X2, share X3, or diagonal) and the carry-back value of the constrained optimum."""
import itertools, numpy as np, json
from scipy.optimize import minimize
exec(open("lemmaE_push.py").read().split("st = {")[0])
rows = [r for r in json.load(open("lemmaE_region.json")) if r["nreg"] == 2]
out = []
for r in rows:
    bits, j = r["bits"], r["j"]
    T = np.zeros((3, 2, 2), int)
    for k, c in enumerate(itertools.product(range(3), range(2), range(2))): T[c] = (bits >> k) & 1
    keep = [a for a in range(3) if a != j]
    US = [(ai, r0, r1) for ai, a in enumerate(keep) for r0 in range(2) for r1 in range(2) if (T[a, r0, r1] + T[j, r0, r1]) % 2]
    reg = sorted({c[1:] for c in US if T[j, c[1], c[2]]}); outc = [i for i, c in enumerate(US) if not T[j, c[1], c[2]]]
    n_out = len(outc)
    def build(x):
        z = np.concatenate([x[:n_out], x[n_out:n_out + 2]]); e = np.exp(z - z.max()); e /= e.sum()
        q = np.exp(x[n_out + 2:] - x[n_out + 2:].max()); q /= q.sum()
        P = np.zeros(len(US)); k = 0
        for i in outc: P[i] = e[k]; k += 1
        for i, c in enumerate(US):
            if T[j, c[1], c[2]]: P[i] = e[n_out + reg.index(c[1:])] * q[c[0]]
        return P
    f = lambda x: -value(US, build(x)); rng = np.random.default_rng(bits); best = (-1, None)
    for t in range(12):
        res = minimize(f, np.zeros(n_out + 4) if t == 0 else rng.normal(scale=2, size=n_out + 4), method="L-BFGS-B")
        if -res.fun > best[0]: best = (-res.fun, build(res.x))
    hc_con, Pc = best; hu = Hc(US)[0]
    push = {}
    for i, (ai, r0, r1) in enumerate(US):
        src = (keep[ai], r0, r1) if T[keep[ai], r0, r1] else (j, r0, r1); push[src] = push.get(src, 0) + Pc[i]
    Sp = list(push); carried = value(Sp, np.array([push[c] for c in Sp]))
    shape = "share X2" if reg[0][0] == reg[1][0] else ("share X3" if reg[0][1] == reg[1][1] else "diagonal")
    out.append(dict(bits=bits, j=j, shape=shape, Hc_U=hu, Hc_U_noncopy=hc_con, Hc_T=r["h0"], carried=carried))
    print(f"T {bits:4d} j={j} {shape:9s} Hc(U)={hu:.4f} noncopy max={hc_con:.4f} carried={carried:.4f} Hc(T)={r['h0']:.4f}", flush=True)
json.dump(out, open("lemmaE_twocell.json", "w"))
gap = max(o["Hc_U"] - o["Hc_U_noncopy"] for o in out)
print("max Hc(U) - noncopy max:", round(gap, 6), "| carried >= Hc(U) in", sum(o["carried"] >= o["Hc_U"] - 1e-5 for o in out), "of", len(out))
import collections; print(collections.Counter(o["shape"] for o in out))
