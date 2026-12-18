"""General gain-loss identity for a split (any number of labels k, any kernel support K, any rest sizes), 2026-12-18.
U = Umax_K(j): every cell (a, r) of S with a != j kept (relabelled), plus copies (b, r) for r in T_j and b in K \ {j}.
phi: a U cell that is a genuine S cell goes to itself; a copy cell (b, r) not in S goes to (j, r). Z = 1 on copy cells.
Claim: value_S(phi_* P') - value_U(P') = sum_v w_v (GAIN_v - LOSS_v) with, for cut v (site 1 on side A, the other side B),
   GAIN_v = I(Z; X_B | Y', X_A) >= 0,   LOSS_v = P(Z=1) I(Y'; X_B | X_A, Z=1)."""
import itertools, numpy as np
rng = np.random.default_rng(3)
def H(d):
    p = np.array([v for v in d.values() if v > 0]); return float(-(p * np.log2(p)).sum())
def marg(P, f):
    d = {}
    for c, p in P.items(): k = f(c); d[k] = d.get(k, 0) + p
    return d
def I(P, f, g, h=lambda c: ()):  # I(f; g | h)
    return H(marg(P, lambda c: (f(c), h(c)))) + H(marg(P, lambda c: (g(c), h(c)))) - H(marg(P, lambda c: (f(c), g(c), h(c)))) - H(marg(P, h))
def value(P, w):
    return (w[0] * I(P, lambda c: c[0], lambda c: c[1:]) + w[1] * I(P, lambda c: c[1], lambda c: (c[0], c[2]))
            + w[2] * I(P, lambda c: c[2], lambda c: (c[0], c[1])))
worst = 0; n = 0
for trial in range(400):
    k = int(rng.integers(3, 6)); n2, n3 = int(rng.integers(2, 4)), int(rng.integers(2, 4))
    S = [c for c in itertools.product(range(k), range(n2), range(n3)) if rng.random() < 0.35]
    if not S: continue
    j = int(rng.integers(k)); K = [j] + list(rng.choice([a for a in range(k) if a != j], size=int(rng.integers(2, k)), replace=False))
    Sset = set(S); Tj = [c[1:] for c in S if c[0] == j]
    U = {}  # U cell -> (phi image, Z)
    for c in S:
        if c[0] != j: U[c] = (c, 0)
    for r in Tj:
        for b in K:
            if b != j and (b,) + r not in Sset: U[(b,) + r] = ((j,) + r, 1)
    if not U: continue
    cellsU = list(U); p = rng.dirichlet(np.ones(len(cellsU)) * 0.7); w = rng.uniform(0.1, 1, 3)
    PU = dict(zip(cellsU, p)); PS = {}
    for c, q in PU.items(): t = U[c][0]; PS[t] = PS.get(t, 0) + q
    lhs = value(PS, w) - value(PU, w)
    # extended cells: (y, x2, x3, z)
    PX = {c + (U[c][1],): q for c, q in PU.items()}; pz = sum(q for c, q in PX.items() if c[3] == 1)
    PZ1 = {c: q / pz for c, q in PX.items() if c[3] == 1} if pz > 0 else {}
    Z = lambda c: c[3]; Y = lambda c: c[0]; X2 = lambda c: c[1]; X3 = lambda c: c[2]
    gain = [I(PX, Z, lambda c: (c[1], c[2]), Y), I(PX, Z, X2, lambda c: (c[0], c[2])), I(PX, Z, X3, lambda c: (c[0], c[1]))]
    loss = [pz * I(PZ1, Y, lambda c: (c[1], c[2])), pz * I(PZ1, Y, X2, X3), pz * I(PZ1, Y, X3, X2)] if pz > 0 else [0, 0, 0]
    rhs = sum(w[v] * (gain[v] - loss[v]) for v in range(3))
    worst = max(worst, abs(lhs - rhs)); n += 1
print(f"{n} random (S, K, j, P') with k = 3..5 labels, rest up to 3x3, random weights: max |LHS - RHS| = {worst:.2e}")
