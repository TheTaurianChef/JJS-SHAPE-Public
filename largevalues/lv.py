"""Large values: facet-type prime sums vs generic sums with identical weights.

D(t) = sum_{n<=N} a_n n^{-it},  a_n = Lambda(n)/sqrt(n) * w(log n / log N),  w(v) = cos^2(pi v / 2)
(the facet's cos^2 taper over the reach).  Compared against
  rand : same |a_n|, same frequencies log n, independent random signs (generic Dirichlet polynomial)
  stein: same |a_n|, fresh random phases at every sample (Steinhaus model; no arithmetic at all)
over random heights t in [T0, 2 T0].  Reported: tail shares of |D|^2 / mean |D|^2 and the max.
Usage: python3 lv.py T0 exponent [samples] [seed]   (N = T0^exponent; Steinhaus uses at most 3,000 samples)"""
import sys, numpy as np
T0, ex = float(sys.argv[1]), float(sys.argv[2])
S = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
rng = np.random.default_rng(seed)
N = int(T0 ** ex)
sv = np.ones(N + 1, bool); sv[:2] = False
for p in range(2, int(N ** .5) + 1):
    if sv[p]: sv[p*p::p] = False
ps = np.nonzero(sv)[0]
n, lam = [], []
for p in ps:
    q = int(p)
    while q <= N: n.append(q); lam.append(np.log(p)); q *= int(p)
n = np.array(n, float); lam = np.array(lam)
v = np.log(n) / np.log(N)
a = lam / np.sqrt(n) * np.cos(np.pi * v / 2) ** 2
ln = np.log(n)
t = rng.uniform(T0, 2 * T0, S)
sg = rng.choice([-1.0, 1.0], len(a))
Dp = np.zeros(S, complex); Dr = np.zeros(S, complex)
for i in range(0, S, 500):
    E = np.exp(-1j * np.outer(t[i:i+500], ln))
    Dp[i:i+500] = E @ a; Dr[i:i+500] = E @ (a * sg)
Ds = np.array([np.sum(a * np.exp(2j * np.pi * rng.random(len(a)))) for _ in range(min(S, 3000))])
print(f"T0={T0:g} N=T0^{ex:g}={N} terms={len(a)} samples={S}")
print(f"{'model':6} {'>4':>8} {'>9':>8} {'>16':>8} {'>25':>8} {'max':>7} {'mean|D|^2':>10}")
for name, D in (("primes", Dp), ("rand", Dr), ("stein", Ds)):
    m = np.abs(D) ** 2; r = m / m.mean()
    print(f"{name:6} " + " ".join(f"{np.mean(r > k):8.5f}" for k in (4, 9, 16, 25)) + f" {r.max():7.2f} {m.mean():10.4f}")
