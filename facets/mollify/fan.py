"""A fan of fixed directions (blades) on the best tile, all on the prime side. Blades = the top-K principal directions of
the tile's weakest direction across 120 heights (the wedge that can fail). For each blade: Montgomery-Vaughan share of its
scalar prime polynomial (provable); the fan's provable cost is the SUM of the blade shares (union bound, since only blades
that hear are forced negative by an off-line zero). Hearing: some blade's form negative with the nearest zero moved delta
off the line; and the distance at which EVERY blade hears (where a geometric-mean bound would be allowed).
Usage: python3 fan.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); Ts = np.linspace(1100, 1400, 120); H = 300.0
M0 = [f.form(T) for T in Ts]; Ps = [f.P(T) for T in Ts]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); order = np.argsort(w)[::-1]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0)
fr = np.concatenate([f.LN, -f.LN]); o = np.argsort(fr); fs = fr[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs)); wmv = np.empty(len(fr)); wmv[o] = 1 + 3*math.pi/(H*dd)
def share(v):
    nv = (np.conj(v) @ f.K @ v).real; a = np.einsum('k,nkl,l->n', np.conj(v), An, v)/nv; b = np.einsum('k,nkl,l->n', np.conj(v), Bn, v)/nv
    c = np.concatenate([f.WT*a, f.WT*b]); pi = min((np.conj(v) @ (M - P) @ v).real/nv for M, P in zip(M0, Ps))
    return np.sum(np.abs(c)**2*wmv)/pi**2
Hd = {d: [f.form(T, d) for T in Ts[::4]] for d in (0.1, 0.2, 0.3, 0.5)}
print(f"best tile (gaps {np.round(np.diff(tile), 2).tolist()}), heights 1100-1400")
for K in (1, 2, 3, 5, 8):
    blades = [V[:, order[i]] for i in range(K)]; sh = [share(b) for b in blades]
    q = lambda b, M: (np.conj(b) @ M @ b).real
    any_hear = {d: np.mean([min(q(b, M) for b in blades) < 0 for M in Hd[d]]) for d in Hd}
    all_hear = {d: np.mean([max(q(b, M) for b in blades) < 0 for M in Hd[d]]) for d in Hd}
    print(f"  fan of {K}: blade shares {', '.join(f'{s:.2f}' for s in sh)} -> union cost {sum(sh):.2f} | some blade hears at d=0.1/0.2/0.3/0.5: "
          + "/".join(f"{any_hear[d]:.2f}" for d in Hd) + " | every blade hears: " + "/".join(f"{all_hear[d]:.2f}" for d in Hd), flush=True)
