"""Find the fifth fin (Jason Viera Sr.). The 4-fin heat sink has true whole-matrix cost 0.86 (< 1) and hears a zero 0.2 off
the line at 97% of heights but only 7% at 0.1. Search for a fifth fin (any direction in the span left over, K-orthogonal
to the four) that improves hearing while keeping the true cost under 1. True cost = mean over the window of the worst
combined prime push (largest eigenvalue squared) / room^2. Usage: python3 fifth.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); Ts = np.linspace(1100, 1400, 120); Tf = np.linspace(1100, 1400, 1500)
M0 = [f.form(T) for T in Ts]; Ps = [f.P(T) for T in Ts]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]
Cp = -WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2; Cm = -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2
E = np.exp(1j*np.outer(Tf, np.concatenate([f.LN, -f.LN]))); Call = np.concatenate([Cp, Cm])
Hd = {d: [f.form(T, d) for T in Ts[::4]] for d in (0.05, 0.1, 0.2)}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
def evaluate(W):
    room = min(lmin(W.conj().T @ (M - P) @ W) for M, P in zip(M0, Ps))
    X = np.einsum('tn,nij->tij', E, np.einsum('ki,nkl,lj->nij', W.conj(), Call, W)); X = (X + np.conj(np.swapaxes(X, 1, 2)))/2
    cost = np.mean(np.max(np.linalg.eigvalsh(X)**2, axis=1))/room**2
    return cost, {d: np.mean([lmin(W.conj().T @ M @ W) < 0 for M in Hd[d]]) for d in Hd}
fmt = lambda c, h: f"true cost {c:.3f} | hears at d=0.05/0.1/0.2: " + "/".join(f"{h[d]:.0%}" for d in h)
print(f"tile has {V.shape[1]} directions; first four fins = top weak directions")
print("  4 fins:", fmt(*evaluate(V[:, :4])))
for j in range(4, V.shape[1]): print(f"  4 + direction {j+1}:", fmt(*evaluate(V[:, list(range(4)) + [j]])))
rng = np.random.default_rng(5); rest = V[:, 4:]; best = None
for it in range(150):
    u = rng.normal(size=rest.shape[1]) + 1j*rng.normal(size=rest.shape[1]); u /= np.linalg.norm(u)
    c, h = evaluate(np.column_stack([V[:, :4], rest @ u]))
    score = h[0.1] + h[0.05] if c < 1 else -1
    if best is None or score > best[0] or (score == best[0] and c < best[1]): best = (score, c, h, u)
print("  best mixed fifth fin of 150 tried:", fmt(best[1], best[2]))
json.dump({'u_re': best[3].real.tolist(), 'u_im': best[3].imag.tolist()}, open('fifth_fin.json', 'w'))
