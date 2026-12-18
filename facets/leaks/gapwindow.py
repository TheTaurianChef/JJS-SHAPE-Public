"""Jason's gap window (2026-12-17 09:15 ET): primes past x^2 (x = height), each weighted by its gap p - x^2.
W(s) = sum_{p > Y} log p * p^(-s) * exp(-(p - Y)/H),  Y = x^2,  at s = 1/2 + i*gamma.
On a zero of order m the explicit formula gives Re W ~ -m * sum_{p>Y} log p e^(-(p-Y)/H) / p  (= signal scale),
so m_est = -Re W / signal. On (gamma = a zero) vs between (midpoint of two zeros). Prime powers ignored (tiny here).
Usage: python3 gapwindow.py"""
import json, numpy as np, mpmath as mp
mp.mp.dps = 20
def primes_in(lo, hi):
    lo = max(lo, 2); r = int(hi ** .5) + 1
    sv = np.ones(r + 1, bool); sv[:2] = False
    for q in range(2, int(r ** .5) + 1):
        if sv[q]: sv[q*q::q] = False
    small = np.nonzero(sv)[0]
    seg = np.ones(hi - lo + 1, bool)
    for q in small:
        st = max(q * q, ((lo + q - 1) // q) * q)
        seg[st - lo::q] = False
    return np.nonzero(seg)[0] + lo
out = []
print(f"{'height':>7} {'width H':>9} {'primes':>9} {'on zero':>14} {'between':>14}")
for k0 in (29, 649, 10142):
    zs = [float(mp.im(mp.zetazero(k))) for k in range(k0, k0 + 5)]
    T = zs[0]; Y = int(T ** 2)
    for b in (1.0, 1.5, 2.0):
        H = T ** b
        if 12 * H > 3e7: continue
        p = primes_in(Y + 1, int(Y + 12 * H)).astype(float)
        w = np.log(p) * np.exp(-(p - Y) / H); lp = np.log(p)
        sig = np.sum(w / p)
        on, bt = [], []
        for i in range(4):
            for g, lst in ((zs[i], on), ((zs[i] + zs[i+1]) / 2, bt)):
                W = np.sum(w * np.exp(-(0.5 + 1j * g) * lp))
                lst.append(float(-W.real / sig))
        out.append({"height": T, "H_exp": b, "primes": len(p), "on": on, "between": bt})
        print(f"{T:7.0f} {'T^'+str(b):>9} {len(p):9d} {np.mean(on):7.2f}±{np.std(on):.2f} {np.mean(bt):7.2f}±{np.std(bt):.2f}")
json.dump(out, open("gapwindow.json", "w"), indent=1)
