"""No-cancellation carry-back (2026-12-18). Split label j with NO cancellation (T_j(r) = 1 => T_a(r) = 0 for the kept labels).
Z = 1{r in R_j}, R_j = {r : T_j(r) = 1} (a function of the rest R = (X2, X3)). Carry-back: Y = Y' if Z = 0, Y = j if Z = 1.
Exact identity (derived 2026-12-18): value_T(phi_* P') - value_U(P') = sum_v w_v Delta_v with
  Delta_1 = H(Z | Y')      - P(Z=1) I(Y'; X2, X3 | Z=1)
  Delta_2 = H(Z | Y', X3)  - P(Z=1) I(Y'; X2 | X3, Z=1)
  Delta_3 = H(Z | Y', X2)  - P(Z=1) I(Y'; X3 | X2, Z=1)
GAIN = uncertainty about being in the split region given the label (and the other site); LOSS = what the split label says about
the rest inside the region. This script checks the identity numerically and asks, for every T and every no-cancellation j,
whether the carry-back holds at the optimal P' and whether the optimal P' has Y' independent of R inside the region (LOSS = 0)."""
import itertools, numpy as np, json
from scipy.optimize import minimize
exec(open("lemmaE_push.py").read().split("st = {")[0])     # value(), Hc(), weights
def Hd(d): p = np.array([x for x in d.values() if x > 0]); return -np.sum(p * np.log2(p))
def ent(P, S, key):
    d = {}
    for i, c in enumerate(S): k = key(c); d[k] = d.get(k, 0) + P[i]
    return Hd(d)
st = {"cases": 0, "push_ok": 0, "identity_err_max": 0.0, "loss_zero": 0, "push_ok_when_loss_pos": 0, "loss_pos": 0}
fails = []
for bits in range(1, 2 ** 12):
    T = np.zeros((3, 2, 2), int)
    for k, c in enumerate(itertools.product(range(3), range(2), range(2))): T[c] = (bits >> k) & 1
    for j in range(3):
        keep = [a for a in range(3) if a != j]
        if any(T[a, r0, r1] and T[j, r0, r1] for a in keep for r0 in range(2) for r1 in range(2)): continue
        if not T[j].any(): continue
        US = [(ai, r0, r1) for ai, a in enumerate(keep) for r0 in range(2) for r1 in range(2) if (T[a, r0, r1] + T[j, r0, r1]) % 2]
        hu, Pu = Hc(US); Z = lambda c: int(T[j, c[1], c[2]] == 1)
        push = {}
        for i, (ai, r0, r1) in enumerate(US):
            src = (keep[ai], r0, r1) if T[keep[ai], r0, r1] else (j, r0, r1); push[src] = push.get(src, 0) + Pu[i]
        Sp = list(push); diff = value(Sp, np.array([push[c] for c in Sp])) - value(US, Pu)
        # identity terms
        HZ = lambda key: ent(Pu, US, lambda c: (Z(c),) + key(c)) - ent(Pu, US, key)
        idx1 = [i for i, c in enumerate(US) if Z(c)]; p1 = sum(Pu[i] for i in idx1)
        if p1 > 1e-12:
            S1 = [US[i] for i in idx1]; P1 = np.array([Pu[i] for i in idx1]) / p1
            e = lambda key: ent(P1, S1, key)
            I1 = e(lambda c: c[0:1]) + e(lambda c: c[1:]) - e(lambda c: c)
            I2 = e(lambda c: (c[0], c[2])) + e(lambda c: c[1:]) - e(lambda c: c) - e(lambda c: (c[2],))
            I3 = e(lambda c: (c[0], c[1])) + e(lambda c: c[1:]) - e(lambda c: c) - e(lambda c: (c[1],))
        else: I1 = I2 = I3 = 0.0
        gain = [HZ(lambda c: (c[0],)), HZ(lambda c: (c[0], c[2])), HZ(lambda c: (c[0], c[1]))]
        loss = [p1 * I1, p1 * I2, p1 * I3]
        pred = sum(w[v] * (gain[v] - loss[v]) for v in range(3))
        st["cases"] += 1; st["identity_err_max"] = max(st["identity_err_max"], abs(pred - diff))
        ok = diff >= -1e-5; st["push_ok"] += ok
        L = sum(w[v] * loss[v] for v in range(3))
        if L < 1e-6: st["loss_zero"] += 1
        else: st["loss_pos"] += 1; st["push_ok_when_loss_pos"] += ok
        if not ok: fails.append((bits, j, round(diff, 4), [round(x, 4) for x in gain], [round(x, 4) for x in loss]))
    if bits % 1024 == 0: print(bits, st, flush=True)
print("DONE", st); print(fails[:8])
json.dump({"stats": st, "fails": fails[:200]}, open("lemmaE_nocancel.json", "w"), default=float)
