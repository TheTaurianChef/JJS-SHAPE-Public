"""Two-sided chirp (Jason Viera Sr., 2026-12-17 09:51): (p/q)^(-it) p^(-it^2) q^(+it^2) in the squared prime sum.
Identity: sum_{p,q} (pq)^(-1/2) (p/q)^(-it) p^(-it^2) q^(it^2) = |sum_p p^(-1/2 - i(t + t^2))|^2, i.e. the arrow sum
read at height u = t + t^2. Tests:
 A. Does it still read zeros at height t?  m_est = -Re S_X / log X, S_X = sum Lambda(n) n^(-1/2 - i phi) e^(-n/X),
    phi = t (plain) vs t + t^2 (chirp), at t = a zero and at a midpoint; X = t^1.25.
 B. Is the leak/cancellation cheaper to prove? Mean value over t in [T, 2T] of |P|^2 for P = sum_{p<=X} p^(-1/2-i phi):
    plain vs chirp vs diagonal sum 1/p; and the off-diagonal leftover |mean - diag|."""
import numpy as np, mpmath as mp
mp.mp.dps = 20
N = 3_000_000
sv = np.ones(N + 1, bool); sv[:2] = False
for q in range(2, int(N ** .5) + 1):
    if sv[q]: sv[q*q::q] = False
ps = np.nonzero(sv)[0]
n, L = [], []
for p in ps:
    q = int(p)
    while q <= N: n.append(q); L.append(np.log(p)); q *= int(p)
n = np.array(n, float); L = np.array(L); ln = np.log(n)
print("A. reading zeros at height t (truth: 1 on a zero, 0 between)")
for k0 in (29, 649):
    res = {"plain": ([], []), "chirp": ([], [])}
    for k in range(k0, k0 + 4):
        g0 = float(mp.im(mp.zetazero(k))); g1 = float(mp.im(mp.zetazero(k + 1)))
        for i, g in enumerate((g0, (g0 + g1) / 2)):
            X = g ** 1.25; m = n <= 12 * X; w = L[m] * np.exp(-n[m] / X)
            for name, phi in (("plain", g), ("chirp", g + g * g)):
                S = np.sum(w * np.exp(-(0.5 + 1j * phi) * ln[m]))
                res[name][i].append(-S.real / np.log(X))
    for name, (on, bt) in res.items():
        print(f"  height ~{g0:6.0f} {name}: on {np.mean(on):6.2f}+-{np.std(on):.2f}   between {np.mean(bt):6.2f}+-{np.std(bt):.2f}")
print("\nB. mean of |P|^2 over t in [T,2T] (diagonal = sum 1/p); X = primes cutoff")
rng = np.random.default_rng(1)
for T, X in ((1e3, 1e3), (1e3, 1e5), (1e4, 1e5), (1e4, 1e6)):
    pp = ps[ps <= X].astype(float); a = pp ** -0.5; lp = np.log(pp); diag = np.sum(1 / pp)
    t = rng.uniform(T, 2 * T, 4000)
    out = {}
    for name, phi in (("plain", t), ("chirp", t + t * t)):
        v = np.empty(len(t))
        for i in range(0, len(t), 200):
            E = np.exp(-1j * np.outer(phi[i:i+200], lp)) @ a
            v[i:i+200] = np.abs(E) ** 2
        out[name] = v.mean()
    print(f"  T={T:g} X={X:g} (X/T={X/T:g}): diag {diag:.3f}  plain {out['plain']:.3f}  chirp {out['chirp']:.3f}")
