# Measure the waste of the Cauchy-Schwarz (squaring) step on the twin bilinear grid. (Jason Viera Sr., 29 Dec 2026)
import numpy as np
import sys
N = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10**7; z = int(round(N ** (1/3)))
isp = np.ones(N + 1, bool); isp[:2] = False
for i in range(2, int(N**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
P = np.nonzero(isp)[0]
C2 = np.prod([(p*(p-2))/((p-1)**2) for p in P[1:200000]])
rows = P[(P > z) & (P <= int(N**0.5))]
Es, Ps = [], []
for p in rows:
    qs = P[(P >= p) & (P <= N // p)]
    hit = isp[p * qs - 2].astype(float)
    dens = 2 * C2 * (p - 1) / (p - 2) / np.log(p * qs - 2) * (np.log(qs) / (np.log(qs) - 1))  # pair density given q prime
    Es.append((hit, dens)); Ps.append(p)
# honest per-row expectation: Hardy-Littlewood row total (as in pqnext.py), spread over the row by 1/log(pq)
t = np.arange(2, N + 1, dtype=float)
E = []; M = 0.0
for (h, d), p in zip(Es, Ps):
    T_ = t[p - 2: N // p - 1]; ex = 2 * C2 * (p - 1) / (p - 2) * np.sum(1 / (np.log(T_) * np.log(p * T_)))
    dd = d / d.sum() * ex; E.append(h - dd); M += ex
print(f"rows {len(rows)}, main term (expected hits) M = {M:.0f}")
r = np.array([e.sum() for e in E]); diag = np.array([(e**2).sum() for e in E]); L = np.array([len(e) for e in E])
T = r.sum(); R = len(r); S = (r**2).sum(); off = S - diag.sum()
print(f"true total T = {T:+.1f}   T^2 = {T*T:.0f}")
print(f"Cauchy-Schwarz bound sqrt(R*sum(row^2)) = {np.sqrt(R*S):.0f} vs true |T| {abs(T):.0f} -> waste {np.sqrt(R*S)/abs(T):.1f}x;  bound = {np.sqrt(R*S)/M*100:.1f}% of main term")
print(f"sum(row^2) = {S:.0f} = diagonal (self-noise) {diag.sum():.0f}  +  off-diagonal (real correlation) {off:+.0f}")
print(f"off-diagonal share of the squared rows: {off/S*100:+.1f}%   (0% = rows are pure independent noise)")
print("by row size p (short rows = large p):")
for lo, hi in ((215, 400), (400, 800), (800, 1600), (1600, 3163)):
    s = (np.array(Ps) > lo) & (np.array(Ps) <= hi)
    print(f"  p {lo:4d}-{hi:4d}: rows {s.sum():3d}  avg row length {L[s].mean():7.0f}  share of sum(row^2) {(r[s]**2).sum()/S*100:5.1f}%"
          f"  diag {diag[s].sum():7.0f}  off {(r[s]**2).sum()-diag[s].sum():+8.0f}  share of signal T {r[s].sum():+7.1f}")
# what a smarter step could hope for: if the off-diagonal could be used and the diagonal removed
print(f"if rows were independent noise (off = 0): bound would be {np.sqrt(R*diag.sum()):.0f}; real rows are quieter, ratio sum(row^2)/diag = {S/diag.sum():.2f}")
