"""Matrix heat sink (Jason Viera Sr.: 'we need a matrix ... if the matrix is squared or cubed we can multiply').
The heat sink's prime part is a K x K Hermitian matrix X(T) = sum_f C_f e^{i f T} (f = +-log p^k). A proof needs its
operator norm (the worst combined push of all fins) under the room. Frobenius MV pays for every entry (cost_1). Squaring
the matrix: ||X||_op^4 <= tr X^4 = ||X^2||_F^2, and X^2 is again a prime sum, now over PRODUCTS of two prime powers, so MV
applies to it: mean ||X||_op^2 <= sqrt(MV bound for X^2) -> cost_2. Truth columns: the actual mean ||X||_op^2 and
(mean tr X^{2k})^{1/k} over the 300-long window, all divided by room^2. Usage: python3 matrixsink.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); H = 300.0; Ts = np.linspace(1100, 1400, 120); Tf = np.linspace(1100, 1400, 1500)
M0 = [f.form(T) for T in Ts]; Ps = [f.P(T) for T in Ts]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]
Cp = -WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2; Cm = -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2   # P(T) = sum Cp e^{iTl} + Cm e^{-iTl}
fr0 = np.concatenate([f.LN, -f.LN]); print(f"best tile, {len(f.LN)} prime powers, window H = {H:.0f}")
def mvw(fr):
    s = np.sort(fr); d = np.full(len(s), np.inf); g = np.diff(s); d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g)
    out = np.empty(len(fr)); out[np.argsort(fr)] = 1 + 3*math.pi/(H*np.maximum(d, 1e-300)); return out
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
for Kf in (2, 4, 8):
    W = V[:, :Kf]; C = np.concatenate([W.conj().T @ Cp @ W, W.conj().T @ Cm @ W]); n = len(C)
    room = min(lmin(W.conj().T @ (M - P) @ W) for M, P in zip(M0, Ps))
    cost1 = np.sum(np.sum(np.abs(C)**2, axis=(1, 2))*mvw(fr0))/room**2
    # X^2 = sum_{i,j} C_i C_j e^{i(f_i+f_j)T}; group equal frequencies (same product of prime powers)
    I, J = np.triu_indices(n); fq = fr0[I] + fr0[J]; key = np.round(fq, 9)
    uk, inv = np.unique(key, return_inverse=True); D = np.zeros((len(uk), Kf, Kf), complex)
    for s0 in range(0, len(I), 400000):
        i, j = I[s0:s0+400000], J[s0:s0+400000]
        prod = C[i] @ C[j] + np.where((i != j)[:, None, None], C[j] @ C[i], 0)
        np.add.at(D, inv[s0:s0+400000], prod)
    cost2 = math.sqrt(np.sum(np.sum(np.abs(D)**2, axis=(1, 2))*mvw(uk)))/room**2
    X = np.einsum('t,nij->tij', np.ones(len(Tf)), np.zeros((1, Kf, Kf)))
    E = np.exp(1j*np.outer(Tf, fr0)); X = np.einsum('tn,nij->tij', E, C); X = (X + np.conj(np.swapaxes(X, 1, 2)))/2
    ev = np.linalg.eigvalsh(X); op2 = np.mean(np.max(ev**2, axis=1))/room**2
    tr = {k: np.mean(np.sum(ev**(2*k), axis=1))**(1/k)/room**2 for k in (1, 2, 3, 4)}
    print(f"  {Kf} fins: provable cost  entry-by-entry {cost1:.2f}  squared matrix {cost2:.2f} | truth: worst-direction {op2:.3f}; "
          f"trace powers k=1..4: " + ", ".join(f"{tr[k]:.3f}" for k in tr) + f" | {len(uk)} product frequencies", flush=True)
