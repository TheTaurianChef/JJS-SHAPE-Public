# Size cut: partner n+2 must have no prime factor below N^(1/3). (Jason Viera Sr., 29 Dec 2026)
import numpy as np
src = open("experiments/steer.py").read().split("N = 10**7")[0]; exec(src.replace("cache=True", "cache=False"))
N = 10**7; Q = 30030; z = int(round(N ** (1/3)))
spf, mu, om = basics(N + 2)
k = np.minimum(om, 3).astype(int); k[:2] = 0
D = int(round(N ** 0.5)); w = steer(N, D, mu)
m = np.arange(N + 3); rough = spf > z; rough[:2] = False
avg = np.bincount(m[rough] % Q, weights=w[rough], minlength=Q) / np.maximum(np.bincount(m[rough] % Q, minlength=Q), 1)
n = np.arange(3, N + 1); a, b = k[3:N + 1], k[5:N + 3]; R = rough[5:N + 3]
wl, wr = w[3:N + 1], w[5:N + 3]; pred = wl * avg[(n + 2) % Q]; act = wl * wr
print(f"partner n+2 rough (no prime factor <= {z}): {R.sum()} of {len(n)} numbers")
print(f"{'partner is':18s} {'count':>8s} {'actual':>9s} {'smooth':>9s}")
for name, s in (("a prime", R & (b == 1)), ("two primes", R & (b == 2)), ("three+ primes", R & (b == 3)), ("ALL rough", R)):
    print(f"{name:18s} {s.sum():8d} {act[s].sum():9.0f} {pred[s].sum():9.0f}")
s = R & (a == 1) & (b == 1); print(f"twins only (n prime too): actual {act[s].sum():.0f}, smooth {pred[s].sum():.0f}")
s = R & (a == 1) & (b == 2); print(f"n prime, n+2 two primes: actual {act[s].sum():.0f}, smooth {pred[s].sum():.0f}")
