"""Building every root-of-unity level in at once (2026-12-15, Jason Viera Sr.: "Can we build it in?").
Summing the root-of-unity filters over ALL orders q, weighted by mu(q)/phi(q), uses the Ramanujan sums
c_q(m) = sum over primitive q-th roots y of y^m. Hardy's identity (1921):  phi(m) Lambda(m) / m = sum_q mu(q) c_q(m) / phi(q),
an exact prime detector built from every cyclotomic level. Truncate the tower at level Q and measure how well it picks out
the primes m <= 2000 (detector value near log p at primes, near 0 elsewhere), as Q grows.  Usage: python3 tower.py"""
import json, numpy as np
from sympy import mobius, totient, factorint
M = 2000
def Lam(m):
    f = factorint(m); return float(np.log(list(f)[0])) if len(f) == 1 else 0.0
target = np.array([totient(m)*Lam(m)/m for m in range(1, M+1)], float)
ms = np.arange(1, M+1); S = np.zeros(M); out = []
checkpoints = (10, 100, 1000, 10000, 40000); q = 0
for Q in checkpoints:
    while q < Q:
        q += 1; mu = int(mobius(q))
        if mu == 0: continue
        k = np.array([k for k in range(1, q+1) if np.gcd(k, q) == 1])
        c = np.real(np.exp(2j*np.pi*np.outer(ms, k)/q).sum(1)) if q <= 400 else None
        if c is None:   # Ramanujan sum via c_q(m) = mu(q/g) phi(q)/phi(q/g), g = gcd(m, q)
            g = np.gcd(ms, q); c = np.array([int(mobius(q//gg))*int(totient(q))/int(totient(q//gg)) for gg in g])
        S += mu*c/int(totient(q))
    isP = target > 0
    err = np.sqrt(np.mean((S - target)**2))
    thr = 0.5*np.log(ms+1); called = S > thr
    tp = int((called & isP).sum()); fp = int((called & ~isP).sum()); fn = int((~called & isP).sum())
    out.append(dict(Q=Q, rms_error=float(err), primes_called=tp, false=fp, missed=fn))
    print(f"tower up to level Q = {Q:6d}: rms error {err:.3f}; detector calls {tp} prime powers right, {fp} false, {fn} missed "
          f"(of {int(isP.sum())} prime powers <= {M})", flush=True)
json.dump(out, open('tower.json', 'w'), indent=1)
