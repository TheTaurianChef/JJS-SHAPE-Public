"""Two staircases (Jason Viera Sr., 2026-12-18 voice): the prime staircase pi(x) under its RH ceiling, and a second staircase
underneath it: primes in one lane, p = 1 mod 10, pi(x;10,1), against its own smooth curve li(x)/4.
Ceiling (RH, Schoenfeld 1976): |pi(x) - li(x)| < sqrt(x) log(x) / (8 pi) for x >= 2657.
Lane ceiling needs GRH for the L-functions mod 10 (open); the same shape sqrt(x) log x is shown for comparison only."""
import numpy as np, json, math
from scipy.special import expi
N = 10**7
s = np.ones(N + 1, bool); s[:2] = False
for p in range(2, int(N**0.5) + 1):
    if s[p]: s[p*p::p] = False
pi = np.cumsum(s)
lane = np.cumsum(s & (np.arange(N + 1) % 10 == 1))
xs = np.unique(np.geomspace(100, N, 4000).astype(int))
li = expi(np.log(xs)) - expi(math.log(2))          # Li(x) = li(x) - li(2)
d_all = pi[xs] - li; d_lane = lane[xs] - li / 4
scale = np.sqrt(xs) * np.log(xs)
ceil = scale / (8 * math.pi)
big = xs >= 2657
out = {
 "N": N, "pi(N)": int(pi[N]), "lane(N)": int(lane[N]), "lane share": lane[N] / pi[N],
 "max |pi-Li|/Schoenfeld ceiling (x>=2657)": float(np.max(np.abs(d_all[big]) / ceil[big])),
 "max |lane-Li/4|/ (sqrt x log x /(8pi))": float(np.max(np.abs(d_lane[big]) / ceil[big])),
 "share of sample points with lane below Li/4": float(np.mean(d_lane < 0)),
 "share of sample points with pi below Li": float(np.mean(d_all < 0)),
 "max |pi-Li|/sqrt(x)": float(np.max(np.abs(d_all) / np.sqrt(xs))),
 "max |lane-Li/4|/sqrt(x)": float(np.max(np.abs(d_lane) / np.sqrt(xs))),
}
for k, v in out.items(): print(f"{k}: {v}")
json.dump(out, open("two_stairs.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].loglog(xs, pi[xs], color="#3060a0", label="all primes  pi(x)")
ax[0].loglog(xs, lane[xs], color="#c06020", label="lane p = 1 mod 10")
ax[0].set_title("Two staircases (log scale)"); ax[0].set_xlabel("x"); ax[0].legend(frameon=False)
ax[1].semilogx(xs, d_all / ceil, color="#3060a0", label="(pi - Li) / RH ceiling")
ax[1].semilogx(xs, d_lane / ceil, color="#c06020", label="(lane - Li/4) / same-shape ceiling")
for y in (1, -1): ax[1].axhline(y, color="gray", lw=0.8, ls="--")
ax[1].axhline(0, color="black", lw=0.5); ax[1].set_ylim(-1.1, 1.3)
ax[1].set_title("Wobble inside the ceiling (+-1 = ceiling)"); ax[1].set_xlabel("x"); ax[1].legend(frameon=False, loc="upper left")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("two_stairs.png", dpi=130)
