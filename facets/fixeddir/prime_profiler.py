"""Prime-side profiler (2026-12-15, Jason Viera Sr.: find the leak; the room profiler showed the zero side is steady, so
profile the provable prime bound). The provable bound on the facet's prime fluctuation over all directions is the
Frobenius Montgomery-Vaughan sum  sum_n |c_n|^2 (1 + 3 pi / (H d_n)), d_n = distance from log n to the nearest other
frequency, divided by (min pressure)^2 (5.76 at T 1000-1500, spacing 0.8; truth 0.92). Split it three ways:
  (1) by prime power n: which primes carry the bound;
  (2) the '1' (diagonal, true mean) part vs the '3 pi/(H d)' (frequency-collision) part;
  (3) the gap between the provable sum and the empirical Frobenius mean, and between Frobenius and the true worst push.
Usage: python3 prime_profiler.py T_lo T_hi spacing heights"""
import sys, math, json, numpy as np, scipy.linalg as la
import fixeddir as F
exec(open('selfinv.py').read().split('def frob_mv')[0].split('import fixeddir as F')[1])
def whiten(Kx):
    e, U = la.eigh(Kx); return U @ np.diag(e**-.5) @ U.T.conj()
C = whiten(F.K0)
Xp = np.einsum('ka,nkl,lb->nab', np.conj(C), alpha, C); Xm = np.einsum('ka,nkl,lb->nab', np.conj(C), np.conj(np.transpose(alpha, (0, 2, 1))), C)
ep = np.sum(np.abs(Xp)**2, axis=(1, 2)); em = np.sum(np.abs(Xm)**2, axis=(1, 2))
diag = ep + em; coll = ep*(wp - 1) + em*(wm - 1); tot = diag + coll
pis, fro, push = [], [], []
for M0, P in zip(F.M0, F.Ps):
    Pi = M0 - P; pis.append(la.eigvalsh(Pi, F.K0)[0]); X = C.conj().T @ P @ C; fro.append(np.sum(np.abs(X)**2))
    push.append(max(la.eigvalsh(-P, Pi)[-1], 0)**2)
pim2 = min(pis)**2
n_of = np.exp(F.LN)
print(f"T {F.Tlo:g}-{F.Thi:g}, {len(F.LN)} prime powers up to {n_of.max():.0f}, min pressure {min(pis):.2f}")
print(f"provable (MV) share {tot.sum()/pim2:.2f} = diagonal (true mean) {diag.sum()/pim2:.2f} + frequency-collision {coll.sum()/pim2:.2f}")
print(f"empirical Frobenius mean {np.mean(fro)/pim2:.2f}; true worst one-sided push (all directions) {np.mean(push):.2f}")
o = np.argsort(-tot)
print("biggest contributors (prime power: share of provable bound, of which collision part):")
for i in o[:10]: print(f"   n = {n_of[i]:7.0f}: {tot[i]/pim2:.3f}  (collision {coll[i]/pim2:.3f}, nearest other log-frequency {F.LN[i] and dd_n[i]:.2e})" if False else f"   n = {n_of[i]:7.0f}: {tot[i]/pim2:.3f}  (collision {coll[i]/pim2:.3f})")
for lo, hi in ((1, 10), (10, 100), (100, 1000), (1000, 1e9)):
    m = (n_of >= lo) & (n_of < hi); print(f"   n in [{lo:g}, {hi:g}): {m.sum():4d} prime powers, share {tot[m].sum()/pim2:.2f} (collision {coll[m].sum()/pim2:.2f})")
json.dump(dict(provable=tot.sum()/pim2, diagonal=diag.sum()/pim2, collision=coll.sum()/pim2, frob=np.mean(fro)/pim2, truth=float(np.mean(push))),
          open('prime_profiler.json', 'w'), indent=1)
