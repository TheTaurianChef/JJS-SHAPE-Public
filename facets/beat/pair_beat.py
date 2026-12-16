"""The beat of the closest zero pair in the primes (2026-12-15, Jason Viera Sr.: link a crowding zero pair to the primes).
Pair: 1977.174 and 1977.271 (gap 0.097, normalised 0.089). In the explicit formula the two waves x^(i gamma) beat with
period 2 pi / delta = 64.8 in log x. Primes up to X hear frequencies only to a resolution of about 2 pi / log X, so:
scan S(t) = |sum_{n <= X} Lambda(n) n^(-1/2 - it) (1 - log n / log X)| for t in 1965-1990 at X = 1e4, 1e5, 1e6, 1e7 and
see whether the pair shows as one merged peak (twice a single zero) or two. Also: where the pair's beat cancels
(log x = pi/delta, x ~ 10^14) and revives (x ~ 10^28).  Usage: python3 pair_beat.py"""
import json, math, numpy as np
Z = np.array(json.load(open('../../visuals/zeros_400_4000.json'))); zs = Z[(Z > 1965) & (Z < 1990)]
Xmax = 10**7
s = np.ones(Xmax+1, bool); s[:2] = False
for i in range(2, int(Xmax**.5)+1):
    if s[i]: s[i*i::i] = False
P = np.nonzero(s)[0]; ns, lam = [], []
for p in P:
    q = int(p)
    while q <= Xmax: ns.append(q); lam.append(math.log(p)); q *= int(p)
ns = np.array(ns, float); lam = np.array(lam); o = np.argsort(ns); ns, lam = ns[o], lam[o]; ln = np.log(ns)
t = np.arange(1965, 1990, 0.01); out = {}
print("zeros in 1965-1990: " + ", ".join(f"{z:.3f}" for z in zs))
for X in (1e4, 1e5, 1e6, 1e7):
    m = ns <= X; w = lam[m]*ns[m]**-0.5*(1 - ln[m]/math.log(X)); S = np.zeros(len(t))
    for k in range(0, len(t), 100):
        S[k:k+100] = np.abs(np.exp(-1j*np.outer(t[k:k+100], ln[m])) @ w)
    pk = [i for i in range(1, len(t)-1) if S[i] > S[i-1] and S[i] > S[i+1] and S[i] > 0.5*S.max()]
    near = [i for i in pk if abs(t[i] - 1977.22) < 0.6]
    single = [S[i] for i in pk if all(abs(t[i] - 1977.22) > 1.5 for _ in [0])]
    out[X] = dict(peaks=[[float(t[i]), float(S[i])] for i in pk])
    print(f"X = {X:.0e} (resolution ~{2*math.pi/math.log(X):.2f}): peaks " + ", ".join(f"{t[i]:.2f}({S[i]:.0f})" for i in pk) +
          f" | pair peak{'s' if len(near) > 1 else ''} at " + ", ".join(f"{t[i]:.2f}" for i in near) +
          (f", height {S[near[0]]:.0f} vs median other peak {np.median(single):.0f}" if near and single else ""), flush=True)
d = 1977.271 - 1977.174
print(f"beat: cancels at log x = pi/delta = {math.pi/d:.1f} (x ~ 10^{math.pi/d/math.log(10):.0f}), revives at x ~ 10^{2*math.pi/d/math.log(10):.0f}")
json.dump(out, open('pair_beat.json', 'w'), indent=1, default=str)
