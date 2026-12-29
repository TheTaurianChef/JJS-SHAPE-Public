# Predict the pair term of the steered twin sum from multiplication + residue-class averages. (29 Dec 2026)
import numpy as np, sys
src = open("experiments/steer.py").read().split("N = 10**7")[0]; exec(src.replace("cache=True", "cache=False"))
N = 10**7; Q = 30030
spf, mu, om = basics(N + 2)
k = np.minimum(om, 3).astype(int); k[:2] = 0
D = int(round(N ** 0.5)); w = steer(N, D, mu)
m = np.arange(N + 3)
avg = np.bincount(m[1:] % Q, weights=w[1:], minlength=Q) / np.maximum(np.bincount(m[1:] % Q, minlength=Q), 1)
n = np.arange(3, N + 1); a, b = k[3:N + 1], k[5:N + 3]
wl, wr = w[3:N + 1], w[5:N + 3]; al, ar = avg[n % Q], avg[(n + 2) % Q]
act = wl * wr
# smooth prediction: keep the exactly-known side (the one whose factor type we're conditioning on), average the other side
pieces = {"twins (P,P)": (a == 1) & (b == 1), "touching a pair (2)": (a == 2) | (b == 2),
          "3+ primes, no pair": ((a == 3) | (b == 3)) & (a != 2) & (b != 2)}
print(f"{'piece':22s} {'actual':>10s} {'predict L':>10s} {'predict R':>10s}   (L: keep n exact, average n+2; R: the other way)")
for name, msk in pieces.items():
    print(f"{name:22s} {act[msk].sum():10.0f} {(wl*ar)[msk].sum():10.0f} {(al*wr)[msk].sum():10.0f}")
print(f"{'TOTAL':22s} {act.sum():10.0f} {(wl*ar).sum():10.0f} {(al*wr).sum():10.0f}")
# pair term alone, by balance of the pair (smaller factor / sqrt n)
sm = spf[n].astype(float); bal = np.log(sm) / np.log(n)
msk2 = (a == 2)
print("pairs on the left (n = p x q), by balance log p / log n of the smaller factor:")
for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .51)):
    s = msk2 & (bal >= lo) & (bal < hi)
    print(f"  {lo:.1f}-{hi:.1f}  count {s.sum():8d}  actual {act[s].sum():9.0f}  predicted {(wl*ar)[s].sum():9.0f}  miss {(act[s].sum()-(wl*ar)[s].sum())/max(1,np.sqrt((wl[s]**2).sum())):+.2f} sigma")
