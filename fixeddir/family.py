"""Small families of K fixed directions: a planted off-line zero is heard if ANY of the K directions goes negative;
the density share adds up over the family (union bound). Directions: top-K principal directions of the per-height
weakest directions. Usage: python3 family.py T_lo T_hi spacing [heights]"""
import fixeddir as F, numpy as np, scipy.linalg as la
w, V = la.eigh(F.K0 @ F.Pr @ F.K0, F.K0); order = np.argsort(w)[::-1]
print(f"T in [{F.Tlo:g},{F.Thi:g}], n = {F.n} bumps; family = top-K principal weak directions")
print(f"  {'K':>2} {'summed MV share':>16}   heard at delta = " + "  ".join(f"{d:4.2f}" for d in F.deltas))
for K in (1, 2, 3, 4, 6, F.n):
    fam = [V[:, order[i]] for i in range(K)]; shares, qs = zip(*[F.mvshare(v) for v in fam])
    heard = [np.mean([min(q(M) for q in qs) < 0 for M in F.Md[d]]) for d in F.deltas]
    print(f"  {K:2d} {sum(shares):16.3f}   " + "  ".join(f"{h:4.2f}" for h in heard))
