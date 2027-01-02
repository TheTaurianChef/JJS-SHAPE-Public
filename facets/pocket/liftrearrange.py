"""Rearranging fakes for the twin facet (2 Jan 2027). See notes/2027-01-02-morning.md.
Fakes keep the expected total and every expected row count equal to the forecast F, but move twins around:
X ~ Bernoulli(F (1 + eps s_a s_b)) with a sign pattern s balanced under F (each row's F-weighted sum of s_b is ~0; residual removed
by a per-row correction so expected row counts match F exactly). Detectors: edge count (sum of X - F), arm (top |eigenvalue| of X - F),
second floor (trace (X - F)^4). z against 40 null draws R ~ Bernoulli(F)."""
import numpy as np, json, time, sys, importlib.util
src = open("facets/pocket/liftfacet.py").read().split("out = {}")[0]
ns = {}; exec(src, ns); build, stats = ns["build"], ns["stats"]
def balanced(s, F):
    # shift s by a constant so that the F-weighted mean is 0 (keeps the total), then the expected row counts: sum_b F_ab s_b ~ 0
    w = F.sum(0); return s - (w @ s) / w.sum()
def fake(F, s, eps, rng):
    Q = F * (1 + eps * np.outer(s, s))
    Q = Q * (F.sum(1, keepdims=True) / Q.sum(1, keepdims=True))         # exact expected row counts = forecast
    Q = (Q + Q.T) / 2; Q = np.clip(Q, 0, 1)
    X = (rng.random(F.shape) < Q).astype(float); return np.triu(X) + np.triu(X, 1).T, Q
out = {}
for x in [float(v) for v in sys.argv[1:]] or [4e6, 4e7, 4e8]:
    t0 = time.time(); P, H, F = build(int(x)); n = len(P); rng = np.random.default_rng(7); pr = np.clip(F, 0, 1)
    null = []
    for k in range(40):
        R = (rng.random(F.shape) < pr).astype(float); R = np.triu(R) + np.triu(R, 1).T; null.append(stats(R, F))
    arr = {k: np.array([d[k] for d in null]) for k in ("edges", "top", "t4")}
    z = lambda k, v: float((v - arr[k].mean()) / arr[k].std())
    pats = {"mod4": np.where(P % 4 == 1, 1.0, -1.0), "hidden": rng.choice([-1.0, 1.0], n),
            "size": np.where(np.arange(n) < n // 2, 1.0, -1.0)}
    row = dict(primes=n, mean_F=float(F.mean()))
    s = stats(H, F); row["real"] = dict(edges_z=z("edges", s["edges"]), arm_z=z("top", s["top"]), t4_z=z("t4", s["t4"]))
    for name, sv in pats.items():
        sb = balanced(sv, F)
        for eps in (0.10, 0.03):
            X, Q = fake(F, sb, eps, rng); st = stats(X, F)
            row[f"{name}_eps{eps}"] = dict(expected_total_shift=float(Q.sum() / F.sum() - 1),
                                           max_row_shift=float(np.max(np.abs(Q.sum(1) / F.sum(1) - 1))),
                                           edges_z=z("edges", st["edges"]), arm_z=z("top", st["top"]), t4_z=z("t4", st["t4"]))
    row["seconds"] = round(time.time() - t0); out[str(int(x))] = row
    print(f"x = {x:.0e}  ({n} primes, {row['seconds']} s)", flush=True)
    for k, v in row.items():
        if isinstance(v, dict):
            extra = f"  total shift {v['expected_total_shift']:+.1e}, worst row {v['max_row_shift']:.1e}" if "expected_total_shift" in v else ""
            print(f"  {k:14s} edges z {v['edges_z']:7.2f}   arm z {v['arm_z']:7.2f}   4-loops z {v['t4_z']:7.2f}{extra}", flush=True)
json.dump(out, open("facets/pocket/liftrearrange.json", "w"), indent=1)
