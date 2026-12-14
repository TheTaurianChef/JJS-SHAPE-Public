"""One ring in the centre, six around it, spinning (Jason Viera Sr.). Along the height line: a thin centre ring (width w)
with three neighbour rings on each side, all of width w; each ring's four fins are re-set from the primes (they spin from
ring to ring). The centre does the hearing. The neighbours lend their wider view: the centre's fixed fins are bounded over
the whole 7-ring cluster J (length 7w) by the mean-value bound, and the worst value inside the centre is controlled from
the cluster by a Sobolev step:  sup_centre |X|^2 <= A + 2|J| sqrt(A B),  A = mean of |X|^2 over J, B = mean of |X'|^2 over J
(Frobenius norms, provable). Also: 'shared fins' = the centre uses the cluster's averaged fins (a ring 7w wide).
Compared with the thin ring alone. Usage: python3 honeycomb.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); dt = 0.02; Tg = np.arange(1100, 1400, dt); Kh = f.K
Tsub = Tg[::5]; blk = {T: la.eigh(f.form(T), f.K)[1][:, :4] for T in Tsub}
Ts = np.linspace(1100, 1399.9, 120); Th = Ts[::4]
M0 = {T: f.form(T) for T in Ts}; Pf = {T: f.P(T) for T in Ts}
Hd = {d: {T: f.form(T, d) for T in Th} for d in (0.05, 0.1, 0.2)}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]
Call = np.concatenate([-WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2, -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2]); fr = np.concatenate([f.LN, -f.LN])
s_ = np.sort(fr); dd = np.full(len(s_), np.inf); g = np.diff(s_); dd[1:] = np.minimum(dd[1:], g); dd[:-1] = np.minimum(dd[:-1], g); dmin = np.empty(len(fr)); dmin[np.argsort(fr)] = dd
mvw = lambda H: 1 + 3*math.pi/(H*dmin)
def fins(a, b):
    ks = [T for T in Tsub if a <= T < b] or [min(Tsub, key=lambda T: abs(T - (a + b)/2))]
    A = Kh @ np.mean([blk[T] @ blk[T].conj().T for T in ks], axis=0) @ Kh; ww, vv = la.eigh((A + A.conj().T)/2, Kh); return vv[:, -4:]
sp = 2*math.pi/math.log(1250/(2*math.pi))
for w in (0.12, 0.3, 0.6):
    edges = np.arange(1100, 1400 + w, w); Wr = [fins(a, a + w) for a in edges[:-1]]; ring = lambda T: min(int((T - 1100)//w), len(Wr) - 1)
    Wsh = [fins(a - 3*w, a + 4*w) for a in edges[:-1]]
    for name, WW in (("spinning centre ring", Wr), ("shared cluster fins", Wsh)):
        room = min(lmin(WW[ring(T)].conj().T @ (M0[T] - Pf[T]) @ WW[ring(T)]) for T in Ts)
        hear = {d: np.mean([lmin(WW[ring(T)].conj().T @ Hd[d][T] @ WW[ring(T)]) < 0 for T in Th]) for d in Hd}
        provs_alone, provs_cluster = [], []
        for r in range(0, len(WW), max(1, len(WW)//25)):
            W = WW[r]; c2 = np.sum(np.abs(np.einsum('ki,nkl,lj->nij', W.conj(), Call, W))**2, axis=(1, 2))
            provs_alone.append(np.sum(c2*mvw(w)))
            J = 7*w; A = np.sum(c2*mvw(J)); B = np.sum(c2*fr**2*mvw(J)); provs_cluster.append(A + 2*J*math.sqrt(A*B))
        print(f"  ring width {w} ({w/sp:.2f} zero gaps), {name}: hears d=0.05/0.1/0.2: " + "/".join(f"{hear[d]:.0%}" for d in hear)
              + f" | provable: thin ring alone (mean only) {np.median(provs_alone)/room**2:8.0f}, centre borrowed from 7-ring cluster (worst value) {np.median(provs_cluster)/room**2:8.0f}", flush=True)
