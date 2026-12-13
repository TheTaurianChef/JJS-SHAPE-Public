"""Transfer test with prime-side packets. For each zero gap, at the height midway through it:
 S_pg(T) = sum_{p <= N} (p/g_p) p^{-1/2-iT} w(log p),  S_L(T) = sum_{n <= N} Lambda(n) n^{-1/2-iT} w(log n),
 N = T^0.9, w(u) = cos^2(pi u / 2 log N) (the facet's taper); features Re, Im, |.|. Added to the earlier packet
 (previous depth + 5 nearby gaps). R^2 on held-out gaps, linear and 7-nearest-neighbour.
Usage: python3 transfer2.py"""
import math, numpy as np
exec(open('transfer.py').read().split('print(f"  {\'packet\'')[0])
Nmax = int(1300**0.9) + 200
sv = np.ones(Nmax + 1, bool); sv[:2] = False
for p in range(2, int(Nmax**.5) + 1):
    if sv[p]: sv[p*p::p] = False
ps = np.nonzero(sv)[0]; gp = np.diff(ps); ps = ps[:-1]
lam = np.zeros(Nmax + 1)
for p in np.nonzero(sv)[0]:
    q = p
    while q <= Nmax: lam[q] = math.log(p); q *= p
nn = np.nonzero(lam)[0]
def S(T, kind):
    N = T**0.9
    if kind == 'pg':
        m = ps <= N; x = ps[m].astype(float); c = x/gp[m]/np.sqrt(x)
    else:
        m = nn <= N; x = nn[m].astype(float); c = lam[nn[m]]/np.sqrt(x)
    w = np.cos(np.pi*np.log(x)/(2*math.log(N)))**2
    s = np.sum(c*w*np.exp(-1j*T*np.log(x))); return [s.real, s.imag, abs(s)]
mid = (z[K] + z[K + 1])/2
Fpg = np.array([S(t, 'pg') for t in mid]); FL = np.array([S(t, 'L') for t in mid])
base = feats('both', 5)
print(f"  {'packet':52s} {'numbers':>7} {'R2 linear':>10} {'R2 neighbours':>14}")
for name, X in (("previous depth + 5 gaps (as before)", base), ("primes/gaps sum alone", Fpg), ("plain prime sum alone", FL),
                ("previous depth + 5 gaps + primes/gaps sum", np.c_[base, Fpg]), ("previous depth + 5 gaps + plain prime sum", np.c_[base, FL]),
                ("previous depth + 5 gaps + both sums", np.c_[base, Fpg, FL])):
    a, b, nte = score(X); print(f"  {name:52s} {X.shape[1]:7d} {a:10.2f} {b:14.2f}")
print(f"  correlation of the two sums' real parts across gaps: {np.corrcoef(Fpg[:,0], FL[:,0])[0,1]:.2f}")
