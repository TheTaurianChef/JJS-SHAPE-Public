"""Spin the heat sink (Jason Viera Sr.): four fins that turn as the height goes up, passing what they carry from one fin to
the next. Spinning the fins INSIDE their own block changes nothing (the block is the same set of directions, like a flip),
so here the spin carries each fin into the next of the tile's eight directions: W(T) = V exp(i w (T - T0) G)[:, :4], G the
'pass to the next fin' generator (cyclic shift, symmetrized), w the spin rate per unit height ('add the height').
Measured in truth: cost = mean worst combined prime push / room^2 (< 1 needed); hearing at 30 heights.
Ceiling for comparison: 'tracking' fins = the four weakest directions at each height (not a prime-side object).
Usage: python3 spinsink.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); Ts = np.linspace(1100, 1400, 120); Tf = np.linspace(1100, 1400, 1500); T0 = 1250.0
M0 = [f.form(T) for T in Ts]; PT = [f.P(T) for T in Ts]; Pf = [f.P(T) for T in Tf]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
n = V.shape[1]; S = np.roll(np.eye(n), 1, axis=0); G = (S + S.T)/2 + 1j*(S - S.T)/2
Th = Ts[::4]; Hd = {d: [f.form(T, d) for T in Th] for d in (0.05, 0.1, 0.2)}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
def run(Wof):
    room = min(lmin(Wof(T).conj().T @ (M - P) @ Wof(T)) for T, M, P in zip(Ts, M0, PT))
    cost = np.mean([np.max(np.linalg.eigvalsh(Wof(T).conj().T @ P @ Wof(T))**2) for T, P in zip(Tf, Pf)])/room**2
    hear = {d: np.mean([lmin(Wof(T).conj().T @ M @ Wof(T)) < 0 for T, M in zip(Th, Hd[d])]) for d in Hd}
    return f"true cost {cost:.3f} | hears at d=0.05/0.1/0.2: " + "/".join(f"{hear[d]:.0%}" for d in hear)
# note: the prime push is measured about its own mean of zero here, as in matrixsink (P has no constant term)
for wr in (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
    Wof = (lambda wr: lambda T: V @ la.expm(1j*wr*(T - T0)*G)[:, :4])(wr)
    print(f"  spin rate {wr:<5} per unit height:", run(Wof), flush=True)
track = {T: la.eigh(f.form(T), f.K)[1][:, :4] for T in np.unique(np.concatenate([Ts, Tf, Th]))}
print("  tracking fins (ceiling, not prime-side):", run(lambda T: track[T]))
