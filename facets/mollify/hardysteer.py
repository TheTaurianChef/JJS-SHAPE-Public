"""Steer the heat sink with Hardy's wave (Jason Viera Sr.). Hardy's Z(t) is computed by the Riemann-Siegel formula,
Z(t) = 2 sum_{n <= N} n^{-1/2} cos(theta(t) - t log n) + correction, with only N = sqrt(t/2pi) terms (about 14 near 1250),
a sum far shorter than the height. Its sign changes locate the zeros on the line; from those the four fins are set (the
four weakest directions of the facet built from the located zeros). Compared with the prime-steered sink (prime powers up
to 4,900). Hearing is tested two ways: the wave still 'sees' the moved zero at its height, or the wave misses it (a zero
off the line gives no crossing there). Usage: python3 hardysteer.py"""
import json, math, os, numpy as np, scipy.linalg as la
from diet import Facet, Hc
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); gam_true = np.array(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'visuals', 'zeros_400_4000.json'))))
th = lambda t: t/2*np.log(t/(2*np.pi)) - t/2 - np.pi/8 + 1/(48*t) + 7/(5760*t**3)
def Z(t, N=None):
    Nf = np.floor(np.sqrt(t/(2*np.pi))).astype(int); NN = int(Nf.max()) if N is None else N; n = np.arange(1, NN + 1)
    use = (n[None, :] <= (Nf[:, None] if N is None else NN))
    main = 2*np.sum(use*n**-0.5*np.cos(th(t)[:, None] - t[:, None]*np.log(n)), axis=1)
    p = np.sqrt(t/(2*np.pi)) - Nf; corr = (-1.0)**(Nf - 1)*(t/(2*np.pi))**-0.25*np.cos(2*np.pi*(p*p - p - 1/16))/np.cos(2*np.pi*p)
    return main + (corr if N is None else 0)
def zeros_from_Z(lo, hi, N=None):
    t = np.arange(lo, hi, 0.01); z = Z(t, N); i = np.where(np.sign(z[:-1]) != np.sign(z[1:]))[0]
    a, b = t[i], t[i + 1]
    for _ in range(25):
        m = (a + b)/2; zm = Z(m, N); left = np.sign(zm) == np.sign(Z(a, N)); a = np.where(left, m, a); b = np.where(left, b, m)
    return (a + b)/2
def formz(T, gam, moved=None, delta=0.0):
    gam = gam[np.abs(gam - T) < 40]; zs = []
    for g in gam: zs += ([delta+1j*g, -delta+1j*g, delta-1j*g, -delta-1j*g] if (moved is not None and abs(g - moved) < 1e-9 and delta > 0) else [1j*g, -1j*g])
    zs = np.array(zs); x = f.x
    a = np.exp(zs[None, :]*x[:, None])*Hc(zs, T)[None, :]; b = np.exp(-np.conj(zs)[None, :]*x[:, None])*Hc(-np.conj(zs), T)[None, :]
    M = a @ b.conj().T; M = (M + M.conj().T)/2; U = np.exp(-1j*T*x); return np.conj(U)[:, None]*M*U[None, :]
Ts = np.linspace(1100, 1399.9, 120); Th = Ts[::4]; Tf = np.linspace(1100, 1399.9, 1500)
M0 = {T: f.form(T) for T in Ts}; Pf = {T: f.P(T) for T in np.concatenate([Ts, Tf])}
Hd = {d: {T: f.form(T, d) for T in Th} for d in (0.05, 0.1, 0.2)}
ideal = {T: la.eigh(M0[T], f.K)[1][:, :4] for T in Ts}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
ref = gam_true[(gam_true > 1060) & (gam_true < 1440)]
if __name__ == "__main__":
    for N in (2, 4, 8, None):
        gz = zeros_from_Z(1055, 1445, N); inner = gz[(gz > 1060) & (gz < 1440)]
        err = np.median(np.abs(inner[:, None] - ref[None, :]).min(0)) if len(inner) else np.inf
        W = {T: la.eigh(formz(T, gz), f.K)[1][:, :4] for T in np.unique(np.concatenate([Ts, Tf]))}
        room = min(lmin(W[T].conj().T @ (M0[T] - Pf[T]) @ W[T]) for T in Ts)
        cost = np.mean([np.max(np.linalg.eigvalsh(W[T].conj().T @ Pf[T] @ W[T])**2) for T in Tf])/room**2
        match = np.mean([np.linalg.norm(ideal[T].conj().T @ f.K @ W[T])**2/4 for T in Ts])
        hear = {d: np.mean([lmin(W[T].conj().T @ Hd[d][T] @ W[T]) < 0 for T in Th]) for d in Hd}
        miss = {}
        for d in Hd:
            h = []
            for T in Th:
                g0 = gam_true[np.argmin(np.abs(gam_true - T))]; gm = gz[np.abs(gz - g0) > 0.05]          # the wave misses the moved zero
                Wm = la.eigh(formz(T, gm), f.K)[1][:, :4]; h.append(lmin(Wm.conj().T @ Hd[d][T] @ Wm) < 0)
            miss[d] = np.mean(h)
        lab = f"Riemann-Siegel, all {int(math.sqrt(1250/(2*math.pi)))} terms + correction" if N is None else f"Hardy's wave with only {N} terms"
        print(f"  {lab}: found {len(inner)} zeros (true {len(ref)}), median error {err:.1e} | match {match:.3f} | true cost {cost:.3f} | "
              f"hears d=0.05/0.1/0.2: " + "/".join(f"{hear[d]:.0%}" for d in hear) + " | if the wave misses the moved zero: " + "/".join(f"{miss[d]:.0%}" for d in miss), flush=True)
