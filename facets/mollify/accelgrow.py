"""Accelerated scaler (Jason Viera Sr.: "Use an accelerated scaler when it starts to get bigger than it can grow. Use the
product of its sums to calculate the predicted difference and square it to grow with it.")
Reading used: (1) grow the tile with the zero spacing until its prime reach e^(span+2) hits the height T (the ceiling: past it
a window of length ~T cannot separate the primes); (2) past the ceiling, grow by the product of its sums: the tile's
Dirichlet polynomial squared puts bumps at all pairwise sums x_i + x_j; that set is squeezed back under the ceiling (more
bumps, same reach), close bumps merged (spacing >= 0.3); (3) predicted difference = provable cost with window H = T minus
the unlimited-window (Parseval) cost, i.e. what the close primes cost. Four fins = four weakest directions at that height.
Usage: python3 accelgrow.py"""
import json, math, numpy as np, scipy.linalg as la
import diet
from diet import Facet
from hardysteer import zeros_from_Z
st = json.load(open('nine_state.json')); tile0 = np.asarray(st['tiles'][st['history'][-1][0]]); span0 = tile0.max() - tile0.min()
lmin = lambda W, M: np.linalg.eigvalsh(W.conj().T @ M @ W)[0]
def merge(x, gap=0.3):
    x = np.sort(x); keep = [x[0]]
    for v in x[1:]:
        if v - keep[-1] >= gap: keep.append(v)
    return np.array(keep)
def run(tile, T0, Ts, F_cache):
    f = Facet(tile); F = [f.form(T) for T in Ts]; Kr = f.K + 1e-10*np.eye(len(tile))
    vs = [la.eigh(M, Kr)[1][:, 0] for M in F]
    Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, Kr)
    W = V[:, np.argsort(w)[::-1]][:, :4]
    room = min(lmin(W, M - f.P(T)) for M, T in zip(F, Ts))
    An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]; c2 = []
    for a, b in ((An, Bn), (Bn, An)):
        C = -WT*(a + np.conj(np.swapaxes(b, 1, 2)))/2; c2.append(np.sum(np.abs(np.einsum('ki,nkl,lj->nij', W.conj(), C, W))**2, axis=(1, 2)))
    c2 = np.concatenate(c2); fr = np.concatenate([f.LN, -f.LN]); o = np.argsort(fr); d = np.full(len(fr), np.inf); g = np.diff(fr[o])
    d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g); dd = np.empty(len(fr)); dd[o] = d
    inf_ = np.sum(c2)/room**2; atT = np.sum(c2*(1 + 3*math.pi/(T0*dd)))/room**2
    hear = {dl: float(np.mean([lmin(W, f.form(T, dl)) < 0 for T in Ts])) for dl in (0.1, 0.2, 0.3)}
    return dict(bumps=len(tile), span=float(tile.max() - tile.min()), primes=int(len(f.LN)), room=room, cost_T=atT, cost_inf=inf_, diff=atT - inf_, hears=hear)
if __name__ == "__main__":
 out = []; rng = np.random.default_rng(3); base = math.log(1250/(2*math.pi))
 print("target: provable cost (window = height) < 1 and hears a zero 0.2 off at >= 90%")
 for T0 in (30000, 300000):
     diet.gam_all = zeros_from_Z(T0 - 45, T0 + 345); Ts = np.sort(rng.uniform(T0, T0 + 300, 40))
     s_full = math.log(T0/(2*math.pi))/base; s_cap = (math.log(T0) - 2)/span0
     print(f"height {T0}: full growth x{s_full:.2f}, ceiling x{s_cap:.2f}", flush=True)
     cands = [(f"grown x{s:.2f}", s*tile0) for s in sorted({1.0, round((1 + s_cap)/2, 2), round(s_cap, 2)})]
     sums = (tile0[:, None] + tile0[None, :]).ravel()
     for gap in (0.5, 0.3, 0.2):
         cands.append((f"product of sums at ceiling (gap {gap})", merge(sums*s_cap/2, gap)))
     cands.append((f"grown x{s_full:.2f} (past ceiling, for reference)", s_full*tile0))
     for lab, tile in cands:
         r = run(tile, T0, Ts, None); r.update(T=T0, label=lab); out.append(r)
         print(f"  {lab}: {r['bumps']} bumps, span {r['span']:.2f}, {r['primes']} prime powers | room {r['room']:.2f} | provable {r['cost_T']:.2f}"
               f" = unlimited {r['cost_inf']:.2f} + difference {r['diff']:.2f} | hears 0.1/0.2/0.3: " + "/".join(f"{v:.0%}" for v in r['hears'].values()), flush=True)
 json.dump(out, open('accelgrow.json', 'w'), indent=1)
