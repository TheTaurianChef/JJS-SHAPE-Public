"""The stone's three ingredients (2026-12-15, Jason Viera Sr.: skipping-stone picture; "build a function that does just
that ... without thinking of zeta"). Two functions with the SAME mirror (functional equation, conductor 5) and the same
rings that never close; only one has independent bounces (an Euler product):
  L(s) = L(s, chi), chi the complex character mod 5 with chi(2) = i        (Euler product + mirror: Selberg class)
  DH(s) = ((1 - i k)/2) L(s, chi) + ((1 + i k)/2) L(s, conj chi),  k = (sqrt(10 - 2 sqrt 5) - 2)/(sqrt 5 - 1)
          (Davenport-Heilbronn: mirror, no Euler product)
Search for zeros OFF the line in 0.55 <= sigma <= 1.3, 1 <= t <= 200: grid of |f|, local minima refined by Newton.
Usage: python3 three_ingredients.py"""
import json, numpy as np, mpmath as mp
mp.mp.dps = 15
k = (mp.sqrt(10 - 2*mp.sqrt(5)) - 2)/(mp.sqrt(5) - 1)
chi = {1: 1, 2: 1j, 3: -1j, 4: -1}
def Lchi(s, c):   # L(s, chi) via Hurwitz zeta
    return sum(c[a]*mp.zeta(s, mp.mpf(a)/5) for a in (1, 2, 3, 4))/mp.power(5, s)
cbar = {a: np.conj(v) for a, v in chi.items()}
L = lambda s: Lchi(s, chi)
DH = lambda s: (1 - 1j*k)/2*Lchi(s, chi) + (1 + 1j*k)/2*Lchi(s, cbar)
out = {}
sig = np.arange(0.55, 1.31, 0.05); ts = np.arange(1, 200, 0.1)
for name, f in (("L(s, chi) [product + mirror]", L), ("Davenport-Heilbronn [mirror only]", DH)):
    A = np.array([[float(abs(f(mp.mpc(s, t)))) for t in ts] for s in sig])
    found = []
    for i in range(len(sig)):
        for j in range(1, len(ts) - 1):
            nb = A[max(i-1, 0):i+2, j-1:j+2]
            if A[i, j] == nb.min() and A[i, j] < 0.5:
                try:
                    z = mp.findroot(f, mp.mpc(sig[i], ts[j]))
                    if abs(f(z)) < 1e-10 and float(z.real) > 0.52 and 1 <= float(z.imag) <= 200:
                        if all(abs(complex(z) - w) > 1e-6 for w in found): found.append(complex(z))
                except Exception:
                    pass
    out[name] = [[w.real, w.imag] for w in sorted(found, key=lambda w: w.imag)]
    print(f"{name}: zeros found off the line (sigma > 0.52, t <= 200): {len(found)}", flush=True)
    for w in sorted(found, key=lambda w: w.imag): print(f"     {w.real:.6f} + {w.imag:.6f} i")
json.dump(out, open('three_ingredients.json', 'w'), indent=1)
