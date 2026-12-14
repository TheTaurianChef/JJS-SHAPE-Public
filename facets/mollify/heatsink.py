"""Heat sink (Jason Viera Sr.): instead of separate fixed blades, a block of K fixed fins (a K-dim subspace spanned by the top
weak directions of the best tile). At each height the 'airflow' picks the best direction INSIDE the block, so the block
hears whenever any combination of fins hears. Provable cost: Montgomery-Vaughan share of the whole K x K prime matrix
(Frobenius: sum over all fin pairs), divided by the squared room of the block. Usage: python3 heatsink.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); Ts = np.linspace(1100, 1400, 120); H = 300.0
M0 = [f.form(T) for T in Ts]; Ps = [f.P(T) for T in Ts]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0)
fr = np.concatenate([f.LN, -f.LN]); o = np.argsort(fr); fs = fr[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs)); wmv = np.empty(len(fr)); wmv[o] = 1 + 3*math.pi/(H*dd)
Hd = {d: [f.form(T, d) for T in Ts[::4]] for d in (0.1, 0.2, 0.3, 0.5)}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
print(f"best tile, heights 1100-1400")
for K in (1, 2, 3, 4, 6, 8):
    W = V[:, :K]
    a = np.einsum('ki,nkl,lj->nij', W.conj(), An, W); b = np.einsum('ki,nkl,lj->nij', W.conj(), Bn, W)
    c = np.concatenate([f.WT[:, None, None]*a, f.WT[:, None, None]*b])
    room = min(lmin(W.conj().T @ (M - P) @ W) for M, P in zip(M0, Ps))
    cost = np.sum(np.abs(c)**2*wmv[:, None, None])/room**2
    hear = [np.mean([lmin(W.conj().T @ M @ W) < 0 for M in Hd[d]]) for d in Hd]
    print(f"  sink of {K} fins: room {room:.3g}, provable cost {cost:.2f} | hears at d=0.1/0.2/0.3/0.5: " + "/".join(f"{h:.2f}" for h in hear), flush=True)
