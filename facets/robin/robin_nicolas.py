"""Robin and Nicolas criteria (2026-12-14, Jason Viera Sr.: 28, perfect numbers, "a shortcut to the primes").
Robin: RH <=> sigma(n) < e^gamma n log log n for all n > 5040.  Nicolas: RH <=> N_k/phi(N_k) > e^gamma log log N_k for every
primorial N_k.  Prints both margins: perfect numbers, colossally abundant (CA) numbers, primorials."""
import math, json
from mpmath import mp, mpf, log, euler, exp
mp.dps = 30
eg = exp(euler)
def primes(n):
    s = bytearray([1])*(n+1); s[0]=s[1]=0
    for i in range(2, int(n**.5)+1):
        if s[i]: s[i*i::i] = bytearray(len(s[i*i::i]))
    return [i for i in range(n+1) if s[i]]
P = primes(2_000_000)
out = {}
# perfect numbers: sigma(n)/n = 2 exactly
perf = [6, 28, 496, 8128, 33550336, 8589869056]
print("Perfect numbers: sigma(n)/n = 2 always; Robin's bound e^gamma log log n:")
for n in perf:
    print(f"   n = {n:>12}: bound {float(eg*log(log(n))):.3f}  (ratio sigma/bound = {float(2/(eg*log(log(n)))):.3f})")
# colossally abundant numbers via epsilon sweep (log-space)
def ca(eps):
    L = mpf(0); r = mpf(1)   # log n, sigma(n)/n
    for p in P:
        # exponent a maximising (p^(a+1)-1)/(p^a (p-1)) / p^(a eps): a = floor(log((p^(1+eps)-1)/(p^eps-1))/log p) - 1
        a = int(math.floor(math.log((p**(1+eps)-1)/(p**eps-1))/math.log(p))) - 1
        if a <= 0: break
        L += a*log(p); r *= (1 - mpf(p)**(-(a+1)))/(1 - mpf(1)/p)
    return L, r
print("Colossally abundant numbers: Robin margin  e^gamma log log n - sigma(n)/n  (must stay > 0 past 5040)")
rows = []
for eps in [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]:
    L, r = ca(eps)
    if L < log(5041): continue
    m = eg*log(L) - r
    rows.append(dict(log_n=float(L), ratio=float(r), margin=float(m)))
    print(f"   log n = {float(L):12.1f}: sigma/n = {float(r):.5f}, bound {float(eg*log(L)):.5f}, margin {float(m):.5f}")
out['ca'] = rows
print("Primorials: Nicolas margin  N/phi(N) - e^gamma log log N  (must stay > 0)")
r = mpf(1); L = mpf(0); rows = []; k = 0
for p in P:
    r *= mpf(p)/(p-1); L += log(p); k += 1
    if k in (2, 5, 10, 100, 1000, 10000, 100000) or p == P[-1]:
        m = r - eg*log(L)
        rows.append(dict(k=k, p=p, margin=float(m), scaled=float(m*mp.sqrt(L))))
        print(f"   k = {k:6d} (p = {p:7d}): margin {float(m):.6f}   margin x sqrt(log N) = {float(m*mp.sqrt(L)):.4f}")
out['primorial'] = rows
json.dump(out, open('robin_nicolas.json', 'w'), indent=1)
