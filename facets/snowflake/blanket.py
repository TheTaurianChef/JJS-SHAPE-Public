# The blanket: average the Weil forms of m snowflakes (Heegner fields). Q_m = Q_zeta + (1/m) sum_d Q_{L_d}.
# Room, hearing of a planted off-line zeta zero, trade-off room/d^2, on zeta-sized facets, heights 40-150.
import sys, os, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import zside, design
from hear import Qline, Qplant, eig
ZZ = zside.Z
order = [3, 4, 7, 8, 11, 19, 43, 67, 163]
LZ = {3: np.load('lzeros.npy')}
for d in order[1:]:
    if os.path.exists(f'lz_{d}.npy'): LZ[d] = np.load(f'lz_{d}.npy')
ds = [d for d in order if d in LZ]; print('fields available:', ds)
rng = np.random.default_rng(5); w = 1.0
def dcrit(Qb, g, x, T, S, hi=0.45):
    r = lambda dd: eig(Qb + Qplant(g, dd, x, w, T), S)[0]
    if r(hi) >= 0: return None
    lo = 1e-4
    for _ in range(24):
        m = (lo + hi)/2
        if r(m) < 0: hi = m
        else: lo = m
    return hi
res = {m: [] for m in range(0, len(ds) + 1)}
for T in np.arange(40, 151, 10.0):
    n = int(round(design.count_in_window(T, w))) + 1
    for rep in range(3):
        x = design.designed_positions(n, w, rng); S = zside.whiten(zside.gram([(x, T)], w))
        Qz = Qline(ZZ, x, w, T); QL = [Qline(LZ[d][LZ[d] < 200], x, w, T) for d in ds]
        g = ZZ[np.argmin(abs(ZZ - T))]
        for m in range(0, len(ds) + 1):
            Qb = Qz + (sum(QL[:m])/m if m else 0)
            e = eig(Qb, S); dc = dcrit(Qb, g, x, T, S)
            res[m].append((float(e[0]/e.mean()), dc))
out = {}
for m, v in res.items():
    rr = np.array([a for a, _ in v]); dd = np.array([b if b is not None else np.nan for _, b in v])
    ok = ~np.isnan(dd); ratio = rr[ok]/dd[ok]**2
    out[m] = dict(rel_room=float(np.median(rr)), d=float(np.nanmedian(dd)), ratio=float(np.median(ratio)), unheard=int((~ok).sum()), n=len(v))
    print(f'{"zeta alone" if m == 0 else f"blanket of {m}":14s}: relative room {np.median(rr):.3f} | hears off-line zero at d >= {np.nanmedian(dd):.3f} '
          f'(unheard up to 0.45: {(~ok).sum()}/{len(v)}) | room/d^2 {np.median(ratio):.2f}', flush=True)
json.dump(dict(fields=ds, res=out), open('blanket.json', 'w'), indent=1)
