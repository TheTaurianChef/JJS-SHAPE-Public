# Jason's weight (log x)^(s-1)/theta^3 as a sieve weight: power k = s-1. Cast beyond, drag back? (29 Dec 2026)
import numpy as np, numba
src = open("experiments/steer.py").read().split("N = 10**7")[0]; exec(src.replace("cache=True", "cache=False"))
@numba.njit
def steerk(N, D, mu, k):
    w = np.zeros(N + 3); L = np.log(D)
    for d in range(1, D + 1):
        if mu[d] != 0:
            c = mu[d] * (np.log(D / d) / L) ** k
            for m in range(d, N + 3, d): w[m] += c
    return w
N = 10**7; Q = 30030; th = 0.5
spf, mu, om = basics(N + 2); z = round(N ** (1/3)); D = int(round(N ** th))
rough = spf > z; rough[:2] = False
n = np.arange(3, N + 1); a, b = om[3:N + 1], om[5:N + 3]; s = rough[3:N + 1] & rough[5:N + 3]
m = np.arange(N + 3)
print(f"N = 1e7, depth theta = {th}, both n and n+2 with no factor below {z}")
print(f"{'k=s-1':>6s} {'pair weight at balance':>22s} {'twins':>8s} {'pairs':>8s} {'F*':>6s} {'total':>9s} {'blind predict':>13s} {'miss':>7s}")
for k in (0.25, 0.5, 1.0, 2.0, 3.0):
    w = steerk(N, D, mu, k); prod = w[3:N + 1] * w[5:N + 3]
    T = prod[s].sum(); tw = prod[s & (a == 1) & (b == 1)].sum(); junk = T - tw
    avg = np.bincount(m[rough] % Q, weights=w[rough], minlength=Q) / np.maximum(np.bincount(m[rough] % Q, minlength=Q), 1)
    pred = (w[3:N + 1] * avg[(n + 2) % Q])[s].sum()
    pw = 1 - (1 - 0.8) ** k   # weight of a pair p*q with log p / log D = 0.8 (a prime always weighs 1)
    print(f"{k:6.2f} {pw:22.3f} {tw:8.0f} {junk:8.0f} {T/junk:6.2f} {T:9.0f} {pred:13.0f} {(pred-T)/T*100:+6.1f}%", flush=True)

# The hook: a sieve can only PROVE a lower bound for the 'both rough' total if the roughness level is below about
# D^(1/4.27) (the 2-dimensional sieve's sieving limit). At D = sqrt N that is N^0.117, not the cube root. Redo there.
z2 = round(N ** 0.117); rough2 = spf > z2; rough2[:2] = False; s2 = rough2[3:N + 1] & rough2[5:N + 3]
print(f"\nprovable roughness level: no factor below {z2} (N^0.117)")
print(f"{'k=s-1':>6s} {'twins':>8s} {'junk':>8s} {'F*':>6s}")
for k in (0.25, 0.5, 1.0, 2.0):
    w = steerk(N, D, mu, k); prod = w[3:N + 1] * w[5:N + 3]
    T = prod[s2].sum(); tw = prod[s2 & (a == 1) & (b == 1)].sum(); junk = T - tw
    print(f"{k:6.2f} {tw:8.0f} {junk:8.0f} {T/junk if junk > 0 else float('inf'):6.2f}")
print("\nsplit of the junk at the provable level into pieces that add and pieces that subtract:")
for k in (0.25, 0.5, 1.0):
    w = steerk(N, D, mu, k); prod = w[3:N + 1] * w[5:N + 3]; j = s2 & ~((a == 1) & (b == 1))
    print(f"  k={k:4.2f}: adds {prod[j & (prod > 0)].sum():9.0f}   subtracts {prod[j & (prod < 0)].sum():9.0f}   twins {prod[s2 & (a==1) & (b==1)].sum():7.0f}")
