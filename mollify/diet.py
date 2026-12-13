"""Put the facet on a diet: a Levinson-Conrey style mollifier M(s) = sum_{m<=y} mu(m) m^{-s} (1 - log m/log y).
Multiplying the facet's transform by M is the same as building it from copies shifted by log m with weights
mu(m) m^{-1/2} (1 - log m/log y), so the mollified facet is again an honest facet (bumps at x_k + log m).
At each height: slack = room/pressure along the direction and hearing (nearest zero at 1/2 + delta) for
 base      : the dense facet's own weakest direction (8 bumps, spacing 0.8)
 mollified : the same direction put on the diet, for y = 6, 12, 30
 refit     : the weakest direction of the bigger mollified bump set (the best that set can do)
A gain means more slack at the same hearing, i.e. leaving the curve slack ~ 5 delta^2.
Usage: python3 diet.py"""
import math, json, numpy as np, scipy.linalg as la, sys
sys.path.insert(0, '..'); import pside
gam_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
E = lambda a: np.where(np.abs(a) < 1e-12, 2.0, 2*np.sinh(a)/np.where(np.abs(a) < 1e-12, 1, a))
Hc = lambda z, T: 0.5*E(z + 1j*T) + 0.25*E(z + 1j*T + 1j*np.pi) + 0.25*E(z + 1j*T - 1j*np.pi)
def mu(m):
    r, k = 1, 2
    while k*k <= m:
        if m % k == 0:
            m //= k
            if m % k == 0: return 0
            r = -r
        k += 1
    return -r if m > 1 else r
class Facet:
    def __init__(s, x):
        s.x = np.asarray(x, float); D = s.x[:, None] - s.x[None, :]; s.K = kap(D)
        LN, WT = pside.primepowers(math.exp(s.x.max() - s.x.min() + 2) + 3); m = LN < s.x.max() - s.x.min() + 2
        s.LN, s.WT = LN[m].copy(), WT[m].copy()
        s.A = kap(s.LN[None, None, :] - D[:, :, None]); s.B = kap(-s.LN[None, None, :] - D[:, :, None])
    def form(s, T, delta=0.0):
        gam = gam_all[np.abs(gam_all - T) < 40]; i0 = int(np.argmin(np.abs(gam - T))); zs = []
        for j, g in enumerate(gam): zs += ([delta+1j*g, -delta+1j*g, delta-1j*g, -delta-1j*g] if (j == i0 and delta > 0) else [1j*g, -1j*g])
        zs = np.array(zs); x = s.x
        a = np.exp(zs[None, :]*x[:, None])*Hc(zs, T)[None, :]; b = np.exp(-np.conj(zs)[None, :]*x[:, None])*Hc(-np.conj(zs), T)[None, :]
        M = a @ b.conj().T; M = (M + M.conj().T)/2; U = np.exp(-1j*T*x); return np.conj(U)[:, None]*M*U[None, :]
    def P(s, T):
        P = -(s.A @ (s.WT*np.exp(1j*T*s.LN)) + s.B @ (s.WT*np.exp(-1j*T*s.LN))); return (P + P.conj().T)/2
    def stats(s, v, T, Md):
        q = lambda M: (np.conj(v) @ M @ v).real/(np.conj(v) @ s.K @ v).real
        M0 = s.form(T); room = q(M0); pres = room - q(s.P(T)); return room/pres, q(Md) < 0
if __name__ == '__main__':
    base = Facet(0.8*np.arange(8))
    rng = np.random.default_rng(6); Ts = rng.uniform(1100, 1400, 60); d = 0.1
    print(f"60 heights in 1100-1400, zero planted {d} off the line; slack = room/pressure (median), heard = share of heights")
    res = {}
    for T in Ts:
        v = la.eigh(base.form(T), base.K)[1][:, 0]; r = base.stats(v, T, base.form(T, d)); res.setdefault('base (8 bumps)', []).append(r)
    for y in (6, 12, 30):
        ms = [m for m in range(1, y + 1) if mu(m) != 0]; am = np.array([mu(m)/math.sqrt(m)*(1 - math.log(m)/math.log(y)) for m in ms])
        X = (0.8*np.arange(8)[:, None] + np.log(ms)[None, :]).ravel(); fac = Facet(X)
        for T in Ts:
            v = la.eigh(base.form(T), base.K)[1][:, 0]
            w = (v[:, None]*am[None, :]).ravel()*np.exp(1j*T*0)        # dephased weights; phases ride with the bumps
            Md = fac.form(T, d); res.setdefault(f'mollified, y = {y} ({len(X)} bumps)', []).append(fac.stats(w, T, Md))
            ev, V = la.eigh(fac.form(T), fac.K + 1e-10*np.eye(len(X))); res.setdefault(f'refit on that set, y = {y}', []).append(fac.stats(V[:, 0], T, Md))
    for k, r in res.items():
        r = np.array(r, dtype=float); print(f"  {k:34s} slack {np.median(r[:,0])*100:7.3f}%   heard {np.mean(r[:,1]):.2f}")
    print("  reference curve (spacing designs): heard ~0.8 at slack ~5%, ~0.99 at slack ~1.6-4.7%")
