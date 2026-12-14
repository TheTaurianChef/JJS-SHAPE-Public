"""Rings instead of a spiral (Jason Viera Sr.). Cut the heights into rings of width w. Inside a ring the four fins are
held FIXED (a fixed block, which is what the mean-value bound handles); at each new ring the fins are re-set from the
primes (the top-4 of the prime-steered block averaged over that ring). Measured vs ring width: true cost, hearing, match to
the perfect spin, and the provable (Frobenius mean-value) cost of one ring with window H = w.
Usage: python3 rings.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); dt = 0.1; Tg = np.arange(1100, 1400, dt); Kh = f.K
blk = np.array([la.eigh(f.form(T), f.K)[1][:, :4] for T in Tg]); proj = np.einsum('tia,tja->tij', blk, blk.conj())
ov = lambda A, B: np.real(np.einsum('ij,jk,kl,li->', A, Kh, B, Kh))/4
Ts = np.linspace(1100, 1399.9, 120); Th = Ts[::4]; Tf = np.arange(1100, 1400, 0.2)
M0 = {T: f.form(T) for T in Ts}; Pf = {T: f.P(T) for T in np.concatenate([Ts, Tf])}
Hd = {d: {T: f.form(T, d) for T in Th} for d in (0.05, 0.1, 0.2)}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]
Call = np.concatenate([-WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2, -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2]); fr = np.concatenate([f.LN, -f.LN])
def mvw(H):
    s = np.sort(fr); d = np.full(len(s), np.inf); g = np.diff(s); d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g)
    out = np.empty(len(fr)); out[np.argsort(fr)] = 1 + 3*math.pi/(H*d); return out
sp = 2*math.pi/math.log(1250/(2*math.pi)); print(f"zero spacing {sp:.2f}")
for nsp in (0.1, 0.25, 0.5, 1, 2, 5, 25):
    w = nsp*sp; edges = np.arange(1100, 1400 + w, w); Wr = []
    for a in edges[:-1]:
        m = (Tg >= a) & (Tg < a + w)
        if not m.any(): m = np.abs(Tg - a) == np.min(np.abs(Tg - a))
        A = Kh @ proj[m].mean(0) @ Kh; ww, vv = la.eigh((A + A.conj().T)/2, Kh); Wr.append(vv[:, -4:])
    Wof = lambda T: Wr[min(int((T - 1100)//w), len(Wr) - 1)]
    rooms = [lmin(Wof(T).conj().T @ (M0[T] - Pf[T]) @ Wof(T)) for T in Ts]; room = min(rooms)
    cost = np.mean([np.max(np.linalg.eigvalsh(Wof(T).conj().T @ Pf[T] @ Wof(T))**2) for T in Tf])/room**2 if room > 0 else float('inf')
    hear = {d: np.mean([lmin(Wof(T).conj().T @ Hd[d][T] @ Wof(T)) < 0 for T in Th]) for d in Hd}
    match = np.mean([ov(proj[min(int(round((T - 1100)/dt)), len(Tg) - 1)], Wof(T) @ Wof(T).conj().T) for T in Ts])
    W = Wr[len(Wr)//2]; C = np.einsum('ki,nkl,lj->nij', W.conj(), Call, W)
    prov = np.sum(np.sum(np.abs(C)**2, axis=(1, 2))*mvw(w))/room**2 if room > 0 else float('inf')
    print(f"  rings {w:6.2f} wide ({nsp} spacings, {len(Wr)} rings): match {match:.3f} | true cost {cost:.3f} | provable cost of a ring {prov:9.1f} | "
          f"hears d=0.05/0.1/0.2: " + "/".join(f"{hear[d]:.0%}" for d in hear), flush=True)
