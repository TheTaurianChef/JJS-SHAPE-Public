"""The filter. Layer 1: at each height pick the tile (of 27) with the most room; each tile's form equals a finite prime sum
by the explicit formula, so the choice uses the primes alone. Layer 2: see the next danger before it happens: the room R(T)
(as a share of the pressure) moves no faster than a speed L, so a sample R(T_i) > 0 guarantees positivity for |T - T_i| < R(T_i)/L.
Measured on T in [1100, 1110], step 0.005: the speed L (largest |dR/dT|), the Bernstein-type bound bandwidth x max size
of the prime part, and how fine a grid certifies every height, for one tile and for the library (best tile at each height).
Usage: python3 filter.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); nine = [st['tiles'][i] for i in st['history'][-1]]
rot = lambda t, k: list(np.concatenate([[0], np.cumsum(np.roll(np.diff(t), k))]))
lib = nine + [rot(t, 2) for t in nine] + [rot(t, 4) for t in nine]
Ts = np.arange(1100, 1110, 0.005); R = np.zeros((len(lib), len(Ts))); Pn = np.zeros((len(lib), len(Ts))); B = []
for j, x in enumerate(lib):
    f = Facet(np.asarray(x)); e, U = la.eigh(f.K); C = U @ np.diag(e**-.5) @ U.conj().T; B.append(f.LN.max())
    for i, T in enumerate(Ts):
        M = f.form(T); P = f.P(T); w, V = la.eigh(M, f.K); v = V[:, 0]; qK = (np.conj(v) @ f.K @ v).real
        R[j, i] = w[0]/(w[0] - (np.conj(v) @ P @ v).real/qK); Pn[j, i] = la.norm(C.conj().T @ P @ C, 2)
def report(name, r, bw, pmax):
    d = np.abs(np.diff(r))/0.005; L = d.max(); pres = 5.16
    print(f"  {name:34s} room min {r.min()*100:6.3f}%  median {np.median(r)*100:5.2f}% | speed L = {L:6.2f} per unit T (Bernstein-type bound {bw*pmax/pres:6.1f})")
    for h in (0.005, 0.02, 0.05, 0.1):
        idx = np.arange(0, len(r), int(round(h/0.005))); ok = r[idx] - L*h/2 > 0
        print(f"      grid every {h:5.3f}: {len(idx)/10:5.0f} samples per unit height, certified intervals {ok.mean()*100:5.1f}%")
j0 = int(np.argmax(np.median(R, 1)))
report(f"single tile (best overall, #{j0+1})", R[j0], B[j0], Pn[j0].max())
best = R.max(0); pick = R.argmax(0)
report("library of 27 (filter picks the best)", best, max(B), Pn.max())
print(f"  the filter switched tiles {int(np.sum(np.diff(pick) != 0))} times in 10 units of height; distinct tiles used: {len(set(pick.tolist()))}")
