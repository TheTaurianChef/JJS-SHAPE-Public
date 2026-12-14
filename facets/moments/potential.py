"""Higher moments (Jason Viera Sr.: "the higher moments is definitely the way to go"; "use the sum of the primes as the
whole and use that whole as a way to measure the weight as we move").
Setting: Alpoge-Furman (arXiv:2608.13637). G = (aL^2)^-1 sum_rho v_rho v_rho^T, v_rho = (phihat(gamma_rho - alpha_k))_k,
alpha_k = T + 2 pi k/L, d = floor(L T/2pi), L = log(T/2pi), phi(u) = chi(L/2+u) chi(L/2-u) psi(u/L)^(1/2), support [-L/2, L/2].
Their bound uses only tr G and ||G||_HS^2:  rank >= 2 tr G - ||G||^2 = (2 - R(psi)) N, R(indicator) = 4/3 -> 2/3.
Question here: with the TRUE zeros (all simple, on the line), how much would the 3rd and 4th moments add?
A rank bound from moments: rank >= sum_i g(lambda_i) for any polynomial g with g(0) = 0 and g(x) <= 1 for all real x.
Degree 2: g = 2x - x^2 (their bound). Degree 3/4: best g by linear programming on the measured moments.
This measures the POTENTIAL only (truth side, RH-world zeros); the prime-side evaluation of tr G^3, tr G^4 is step 2.
Usage: python3 potential.py"""
import json, math, sys, numpy as np, scipy.optimize as so
import os
_here = os.getcwd(); _m = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mollify')
sys.path.insert(0, _m); os.chdir(_m)
from hardysteer import zeros_from_Z
os.chdir(_here)

def chi(x):                                    # smooth step: 0 for x <= 0, 1 for x >= 1
    s = lambda u: np.where(u > 0, np.exp(-1/np.maximum(u, 1e-300)), 0.0)
    x = np.clip(x, 0, 1); return s(x)/(s(x) + s(1 - x))
def make_phihat(L, psi):
    u = np.linspace(0, L/2, 4001); ph = chi(L/2 + u)*chi(L/2 - u)*np.sqrt(np.maximum(psi(u/L), 0))
    a = 2*np.trapezoid(ph**2, u)/L
    tau = np.linspace(0, 60, 24001); F = 2*np.trapezoid(ph[None, :]*np.cos(tau[:, None]*u[None, :]), u, axis=1)
    return (lambda t: np.interp(np.abs(t), tau, F, right=0.0)), a
WINDOWS = {'indicator': lambda s: np.where(np.abs(s) <= 0.5, 1.0, 0.0),
           'Montgomery-Taylor': lambda s: np.where(np.abs(s) <= 0.5, np.cos(math.sqrt(2)*s), 0.0)}
def R_exact(psi):
    s = np.linspace(-0.5, 0.5, 2001); p = psi(s); I1 = np.trapezoid(p, s); I2 = np.trapezoid(p*p, s)
    D = np.abs(s[:, None] - s[None, :]); I3 = np.trapezoid(np.trapezoid(D*p[None, :], s, axis=1)*p, s)
    return (I2 + I3)/I1**2

def best_poly(m, deg, xmax):
    """maximise sum_k c_k m_k over g(x) = sum_{k=1..deg} c_k x^k with g(x) <= 1 on a fine grid of [-xmax, xmax]
    (and leading coefficient <= 0 for even degree, so g stays bounded above beyond the grid)."""
    xs = np.linspace(-xmax, xmax, 4001); A = np.stack([xs**k for k in range(1, deg + 1)], 1)
    bounds = [(None, None)]*deg
    if deg % 2 == 0: bounds[-1] = (None, 0)
    else: bounds[-1] = (0, 0)                                   # odd top degree would be unbounded: drop it
    r = so.linprog(-np.array(m[:deg]), A_ub=A, b_ub=np.ones(len(xs)), bounds=bounds, method='highs')
    return -r.fun if r.success else np.nan, r.x

if __name__ == "__main__":
    out = []
    for T in (2000.0, 5000.0):
        L = math.log(T/(2*math.pi)); d = int(L*T/(2*math.pi)); alpha = T + 2*math.pi*np.arange(d)/L
        gz = zeros_from_Z(T - math.sqrt(T) - 5, 2*T + math.sqrt(T) + 5); gz = gz[(gz >= T - math.sqrt(T)) & (gz < 2*T + math.sqrt(T))]
        N = int(np.sum((gz >= T) & (gz < 2*T)))
        for name, psi in WINDOWS.items():
            ph, a = make_phihat(L, psi)
            V = ph(gz[:, None] - alpha[None, :])                    # zeros x d
            G = (V.T @ V)/(a*L*L)
            lam = np.linalg.eigvalsh(G); m = [float(np.sum(lam**k)/N) for k in range(1, 5)]
            rank_true = int(np.sum(lam > 1e-6*lam.max()))
            b2 = 2*m[0] - m[1]; b4, c4 = best_poly(m, 4, max(3.0, lam.max()*1.05))
            rec = dict(T=T, window=name, L=L, d=d, N=N, zeros_used=len(gz), m=m, R_measured=m[1], R_exact=R_exact(psi),
                       rank_true_over_N=rank_true/N, bound_deg2=b2, bound_deg4=float(b4), g4=list(map(float, c4)),
                       lam_max=float(lam.max()), share_lam_gt_1p5=float(np.mean(lam[lam > 1e-6] > 1.5)))
            out.append(rec)
            print(f"T={T:.0f} {name:18s} d={d} N={N} | tr G/N {m[0]:.3f}, ||G||^2/N {m[1]:.3f} (R = {rec['R_exact']:.3f}), "
                  f"tr G^3/N {m[2]:.3f}, tr G^4/N {m[3]:.3f} | rank/N truth {rank_true/N:.3f} | bound from 2 moments {b2:.3f}, "
                  f"from 4 moments {b4:.3f} | largest eigenvalue {lam.max():.2f}", flush=True)
    json.dump(out, open('potential.json', 'w'), indent=1)
