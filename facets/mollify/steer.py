"""Build the prime-steered spinning heat sink (Jason Viera Sr.). The facet's form is exactly a smooth background D(T)
(the Gamma-factor part, no zeros in it) plus the prime part P(T) (explicit formula). So the fins can be steered by the
primes alone: at each height, take the four weakest directions of D(T) + P_y(T), where P_y keeps only prime powers up to
y. With all prime powers (y = e^9.35 here) this IS the tracking heat sink, built without knowing any zero.
Measured: true cost (worst combined prime push / room^2, < 1 needed), hearing at 30 heights, and how well the steered
block matches the ideal one (mean squared overlap, 1 = perfect). Usage: python3 steer.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); Ts = np.linspace(1100, 1400, 120); Tf = np.linspace(1100, 1400, 1500); Th = Ts[::4]
D = lambda T: f.form(T) - f.P(T)
def Py(T, ly):
    m = f.LN <= ly; P = -(f.A[:, :, m] @ (f.WT[m]*np.exp(1j*T*f.LN[m])) + f.B[:, :, m] @ (f.WT[m]*np.exp(-1j*T*f.LN[m]))); return (P + P.conj().T)/2
M0 = {T: f.form(T) for T in Ts}; Pf = {T: f.P(T) for T in np.concatenate([Ts, Tf])}
Hd = {d: {T: f.form(T, d) for T in Th} for d in (0.05, 0.1, 0.2)}
ideal = {T: la.eigh(M0[T] if T in M0 else f.form(T), f.K)[1][:, :4] for T in Ts}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
print(f"{len(f.LN)} prime powers up to e^{f.LN.max():.2f} = {math.exp(f.LN.max()):.0f}")
for ly in (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, f.LN.max()):
    W = {}
    for T in np.unique(np.concatenate([Ts, Tf, Th])):
        Dm = D(T) if T not in M0 else M0[T] - Pf[T]
        W[T] = la.eigh(Dm + Py(T, ly), f.K)[1][:, :4]
    room = min(lmin(W[T].conj().T @ (M0[T] - Pf[T]) @ W[T]) for T in Ts)
    cost = np.mean([np.max(np.linalg.eigvalsh(W[T].conj().T @ Pf[T] @ W[T])**2) for T in Tf])/room**2
    hear = {d: np.mean([lmin(W[T].conj().T @ Hd[d][T] @ W[T]) < 0 for T in Th]) for d in Hd}
    ov = np.mean([np.linalg.norm(ideal[T].conj().T @ f.K @ W[T])**2/4 for T in Ts])
    nP = int(np.sum(f.LN <= ly))
    print(f"  steered by prime powers up to {math.exp(ly):>6.0f} ({nP:>4} of them): match {ov:.3f} | true cost {cost:.3f} | "
          f"hears d=0.05/0.1/0.2: " + "/".join(f"{hear[d]:.0%}" for d in hear), flush=True)
