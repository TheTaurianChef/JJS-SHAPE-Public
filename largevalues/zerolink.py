"""Theory check: the facet prime sum is a sum over nearby zeros (explicit formula).

D(t) = sum_n Lambda(n) n^{-1/2-it} W(log n),  W(u) = cos^2(pi u / 2L) on [0, L],  L = log N.
Explicit formula (zeros on the line, rho = 1/2 + i gamma):  D(t) ~ -sum_gamma H(gamma - t) + smooth,
H(xi) = int_0^L W(u) e^{i xi u} du  (height L/2, width ~ 1/L).  So a spike of D at t needs zeros
bunched within ~1/L of t.  Fits D = a * Z + b by least squares and reports R^2, plus how the
spikes relate to the local zero count.  Uses the 3,272 true zeros in [400, 4000].
Usage: python3 zerolink.py T0 exponent [samples]"""
import sys, json, numpy as np
T0, ex = float(sys.argv[1]), float(sys.argv[2]); S = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
g = np.array(json.load(open(sys.argv[4] if len(sys.argv) > 4 else '../../visuals/zeros_400_4000.json')), float)
N = int(T0 ** ex); L = np.log(N)
sv = np.ones(N + 1, bool); sv[:2] = False
for p in range(2, int(N ** .5) + 1):
    if sv[p]: sv[p*p::p] = False
ps = np.nonzero(sv)[0]; n, lam = [], []
for p in ps:
    q = int(p)
    while q <= N: n.append(q); lam.append(np.log(p)); q *= int(p)
n = np.array(n, float); a = np.array(lam) / np.sqrt(n) * np.cos(np.pi * np.log(n) / (2 * L)) ** 2; ln = np.log(n)
rng = np.random.default_rng(7); t = np.sort(rng.uniform(T0, 1.5 * T0, S))
D = np.concatenate([np.exp(-1j * np.outer(t[i:i+200], ln)) @ a for i in range(0, S, 200)])
def I(q):
    q = np.asarray(q, complex); out = np.full(q.shape, L, complex); m = np.abs(q) > 1e-12
    out[m] = (np.exp(1j * q[m] * L) - 1) / (1j * q[m]); return out
def H(xi): return .5 * I(xi) + .25 * I(xi + np.pi / L) + .25 * I(xi - np.pi / L)
Z = np.array([-np.sum(H(g[np.abs(g - tt) < 60] - tt)) for tt in t])
A = np.c_[Z, np.ones(S)]; c, *_ = np.linalg.lstsq(A, D, rcond=None); R = D - A @ c
r2 = 1 - np.sum(np.abs(R)**2) / np.sum(np.abs(D - D.mean())**2)
m = np.abs(D)**2 / np.mean(np.abs(D)**2); near = np.array([np.sum(np.abs(g - tt) < 1.5 / L) for tt in t])
print(f"T0={T0:g} N=T0^{ex:g} L={L:.2f} samples={S}: fit a={c[0].real:+.3f}{c[0].imag:+.3f}i  R^2={r2:.4f}")
for k in range(4):
    s = near == k
    if s.any(): print(f"  zeros within 1.5/L of t: {k}  share of t {s.mean():.3f}  mean |D|^2/mean {m[s].mean():5.2f}  max {m[s].max():5.2f}")
top = np.argsort(m)[-10:]
print("  ten largest spikes: zeros within 1.5/L =", near[top].tolist(), " nearest-zero gap x L =", [round(float(np.min(np.abs(g - t[i])) * L), 2) for i in top])
