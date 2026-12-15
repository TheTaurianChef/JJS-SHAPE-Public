"""Start from the blow-ups (2026-12-15, Jason Viera Sr.: "take the ones that went beyond the wall and use those as a
position to begin").
1. Where does the mollifier leftover |1 - zeta M| blow up? Peaks of |E0| (Conrey length T^(4/7)) vs the 41 zeros in
   [1000, 1050]: how many zeros sit on a peak, how many peaks are false.
2. Start a short local facet at each spot: room of a count-sized facet (prime side only) tuned at the peak heights,
   compared with facets tuned at the zeros themselves, at the midpoints between zeros, and at random heights.
Usage: python3 blowup_start.py"""
import sys, json, numpy as np, mpmath as mp, scipy.linalg as la
sys.path.insert(0, '..')
from pside import build
from design import count_in_window, designed_positions
mp.mp.dps = 20
T0, T1 = 1000.0, 1050.0
t = np.linspace(T0, T1, 5001)
zt = np.array([complex(mp.zeta(0.5 + 1j*x)) for x in t])
def mobius(N):
    mu = np.ones(N+1, int); mu[0] = 0; isp = np.ones(N+1, bool)
    for p in range(2, N+1):
        if isp[p]: isp[2*p::p] = False; mu[p::p] *= -1; mu[p*p::p*p] = 0
    return mu
y = T0**(4/7); n = np.arange(1, int(y)+1); c = mobius(int(y))[1:]*np.log(y/n)/np.log(y)
E = np.abs(1 - zt*(np.exp(-np.outer(0.5 + 1j*t, np.log(n))) @ c))
pk = np.array([t[i] for i in range(1, len(t)-1) if E[i] > E[i-1] and E[i] > E[i+1] and E[i] > 1.2])
Z = np.load('../../data/zeros1500.npy'); z = Z[(Z > T0 + .3) & (Z < T1 - .3)]
d_z = np.array([np.min(np.abs(pk - q)) for q in z]); d_p = np.array([np.min(np.abs(z - q)) for q in pk])
print(f"1. {len(pk)} blow-up peaks (|1 - zeta M| > 1.2), {len(z)} zeros. Zeros with a peak within 0.15: "
      f"{np.sum(d_z < .15)}/{len(z)} (median distance {np.median(d_z):.3f}); peaks with no zero within 0.15: {np.sum(d_p >= .15)}")
def room(T, w=0.5, rng=np.random.default_rng(3)):
    nb = int(round(count_in_window(T, w))) + 1
    x = designed_positions(nb, w, rng); Q, G = build(x, w, T)
    gv, gV = la.eigh(G); k = gv > 1e-9*gv.max(); S = gV[:, k]/np.sqrt(gv[k])
    return la.eigvalsh(S.T @ Q @ S)[0]
mids = (z[1:] + z[:-1])/2; rnd = np.random.default_rng(7).uniform(T0 + 1, T1 - 1, len(pk))
res = {}
for lab, hs in (("at the blow-up peaks", pk), ("at the true zeros", z), ("midway between zeros", mids), ("at random heights", rnd)):
    r = np.array([room(h) for h in hs]); res[lab] = r.tolist()
    print(f"2. facets tuned {lab:22s}: room median {np.median(r):.4f}, min {r.min():.4f}, all positive {bool((r > 0).all())}", flush=True)
json.dump(dict(peaks=pk.tolist(), zeros=z.tolist(), rooms=res), open('blowup_start.json', 'w'))
