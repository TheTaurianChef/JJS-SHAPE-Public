"""Long-run values of the higher moments (Jason Viera Sr.: "Yes, do that.").
As T -> oo, in unfolded units (mean zero spacing 1, feelers alpha_k at the integers), the Alpoge-Furman matrix has the
same non-zero eigenvalues as the zeros x zeros kernel matrix S_{rho,sigma} = kappa(x_rho - x_sigma), with
kappa(x) = (1/int psi) int_{-1/2}^{1/2} psi(s) e^{2 pi i x s} ds  (sinc for the indicator window): the sampling identity
sum_k Psi(x-k) Psi(y-k) = kappa(x-y) for windows of width 1. So tr G^k / N -> (1/N) tr S^k, which depends only on the
statistics of the zeros. Montgomery's pair correlation gives ||G||^2/N -> 4/3 (checked below). For the 3rd and 4th
moments the long-run values are those of the sine-kernel (GUE) statistics, which the zeros follow (Montgomery-Odlyzko;
Rudnick-Sarnak in restricted ranges): sampled here with random unitary (CUE) matrices, n eigenvalues unfolded to spacing 1,
periodic kernel. Also: the same kernel on the true zeros near 5,000, 100,000 and 1,000,000 (Hardy's wave), and on
Poisson (independent) points as a contrast. Usage: python3 longrun.py"""
import json, math, os, sys, numpy as np, scipy.optimize as so
_here = os.getcwd(); _m = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mollify'); sys.path.insert(0, _m); os.chdir(_m)
from hardysteer import zeros_from_Z
os.chdir(_here)

def kappa_fn(psi):
    s = np.linspace(-0.5, 0.5, 4001); p = psi(s); I = np.trapezoid(p, s)
    xs = np.linspace(0, 60, 60001); k = np.trapezoid(p[None, :]*np.cos(2*np.pi*xs[:, None]*s[None, :]), s, axis=1)/I
    return lambda x: np.interp(np.abs(x), xs, k, right=0.0)
WINDOWS = {'indicator': lambda s: np.where(np.abs(s) <= 0.5, 1.0, 0.0),
           'Montgomery-Taylor': lambda s: np.where(np.abs(s) <= 0.5, np.cos(math.sqrt(2)*s), 0.0)}

def best_poly(m, deg, xmax):
    xs = np.linspace(-xmax, xmax, 6001); A = np.stack([xs**k for k in range(1, deg + 1)], 1)
    bounds = [(None, None)]*deg; bounds[-1] = (None, 0) if deg % 2 == 0 else (0, 0)
    r = so.linprog(-np.array(m[:deg]), A_ub=A, b_ub=np.ones(len(xs)), bounds=bounds, method='highs')
    return float(-r.fun), r.x

def moments(x, kap, period=None):
    D = x[:, None] - x[None, :]
    if period is not None: D = (D + period/2) % period - period/2
    S = kap(D); lam = np.linalg.eigvalsh(S); n = len(x)
    return [float(np.sum(lam**k)/n) for k in range(1, 5)], float(lam.max())

def cue(n, rng):
    Z = (rng.standard_normal((n, n)) + 1j*rng.standard_normal((n, n)))/math.sqrt(2)
    Q, R = np.linalg.qr(Z); Q = Q*(np.diag(R)/np.abs(np.diag(R)))[None, :]
    th = np.sort(np.angle(np.linalg.eigvals(Q))) % (2*np.pi); return np.sort(th)*n/(2*np.pi)

if __name__ == "__main__":
    rng = np.random.default_rng(1); out = []
    for name, psi in WINDOWS.items():
        kap = kappa_fn(psi); rows = {}
        ms = []; mx = 0
        for _ in range(4):
            m, lmx = moments(cue(2000, rng), kap, period=2000.0); ms.append(m); mx = max(mx, lmx)
        rows['long run (GUE statistics, 4 samples of 2,000)'] = (np.mean(ms, 0).tolist(), mx, np.std(ms, 0).tolist())
        for T in (5000.0, 100000.0, 1000000.0):
            span = 2400.0*2*math.pi/math.log(T/(2*math.pi))
            gz = zeros_from_Z(T, T + span); x = (gz/(2*math.pi))*np.log(gz/(2*math.pi*math.e))      # unfolded: N(t) ~ smooth count
            m, lmx = moments(x - x[0], kap); rows[f'true zeros near {T:,.0f} ({len(gz)} zeros)'] = (m, lmx, None)
        pm = []
        for _ in range(4):
            x = np.sort(rng.uniform(0, 2000, 2000)); m, lmx = moments(x, kap, period=2000.0); pm.append(m); mx = max(mx, lmx)
        rows['contrast: independent (Poisson) points'] = (np.mean(pm, 0).tolist(), mx, None)
        print(f"window: {name}", flush=True)
        for lab, (m, lmx, sd) in rows.items():
            b2 = 2*m[0] - m[1]; b4, g = best_poly(m, 4, max(3.0, 1.05*lmx))
            out.append(dict(window=name, case=lab, m=m, sd=sd, lam_max=lmx, bound2=b2, bound4=b4, g4=list(map(float, g))))
            print(f"  {lab:48s} ||G||^2/N {m[1]:.3f}, tr G^3/N {m[2]:.3f}, tr G^4/N {m[3]:.3f} | bound 2 moments {b2:.3f}, "
                  f"4 moments {b4:.3f}", flush=True)
    json.dump(out, open('longrun.json', 'w'), indent=1)
