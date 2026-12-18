"""Independence lemma, case split (2026-12-18). Lightest label j, no cancellation. Region R_j = rest-cells of label j.
|R_j| = 1: LOSS = 0 automatically (R is constant on the region), so the carry-back holds: PROVED for single-cell regions.
For |R_j| >= 2, record the lightest weight wt_j under P*, whether LOSS = 0 at the optimal P', and the carry-back outcome."""
import itertools, numpy as np, json
exec(open("lemmaE_push.py").read().split("st = {")[0])
rows = []
for bits in range(1, 2 ** 12):
    T = np.zeros((3, 2, 2), int)
    for k, c in enumerate(itertools.product(range(3), range(2), range(2))): T[c] = (bits >> k) & 1
    S0 = [c for c in itertools.product(range(3), range(2), range(2)) if T[c]]
    h0, P0 = Hc(S0); wt = np.zeros(3)
    for i, c in enumerate(S0): wt[c[0]] += P0[i]
    for j in range(3):
        if wt[j] > wt.min() + 1e-4 or not T[j].any(): continue
        keep = [a for a in range(3) if a != j]
        if any(T[a, r0, r1] and T[j, r0, r1] for a in keep for r0 in range(2) for r1 in range(2)): continue
        nreg = int(T[j].sum())
        US = [(ai, r0, r1) for ai, a in enumerate(keep) for r0 in range(2) for r1 in range(2) if (T[a, r0, r1] + T[j, r0, r1]) % 2]
        hu, Pu = Hc(US)
        # LOSS_1 inside region: I(Y'; R | Z=1)
        reg = [(i, c) for i, c in enumerate(US) if T[j, c[1], c[2]]]
        p1 = sum(Pu[i] for i, _ in reg); I1 = 0.0
        if p1 > 1e-9:
            py = {}; pr = {}; pj = {}
            for i, c in reg:
                q = Pu[i] / p1; py[c[0]] = py.get(c[0], 0) + q; pr[c[1:]] = pr.get(c[1:], 0) + q; pj[c] = q
            I1 = sum(q * np.log2(q / (py[c[0]] * pr[c[1:]])) for c, q in pj.items() if q > 1e-12)
        rows.append(dict(bits=bits, j=j, nreg=nreg, wtj=float(wt[j]), p1=float(p1), I1=float(I1), ok=bool(hu <= h0 + 1e-5), hu=float(hu), h0=float(h0)))
json.dump(rows, open("lemmaE_region.json", "w"))
import collections
for n in sorted(set(r["nreg"] for r in rows)):
    R = [r for r in rows if r["nreg"] == n]
    print(f"|R_j|={n}: {len(R)} pairs, bound ok {sum(r['ok'] for r in R)}, I1>0 at P': {sum(r['I1'] > 1e-6 for r in R)}, "
          f"wt_j = 0: {sum(r['wtj'] < 1e-4 for r in R)}, p1 (mass of region under P') max {max(r['p1'] for r in R):.3f}")
