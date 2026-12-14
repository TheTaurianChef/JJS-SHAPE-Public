"""A three-moment version of the rank-trace inequality (Jason Viera Sr.: "Okay, let's try it.").
Alpoge-Furman Lemma 3.2 (degree 2): rank P1 >= 2 tr P1 + 4 tr Q' - 4b - ||P1 + Q'||^2, then
tr P1 + 2 n+(Q') <= N turns it into  s1 >= (2 - R) N.
Degree-3 ansatz, same bookkeeping (beta = 2 alpha, eta = 2 alpha):
    rank P1 >= alpha tr P1 + 2 alpha tr Q' - 2 alpha b + gamma tr G^2 + delta tr G^3
  =>  s1 >= (alpha + gamma m2 + delta m3) N      (tr G = N, m_k = tr G^k / N from the primes).
SCALAR (commuting) model first: every eigen-direction is one of
    simple on-line   x >= 0 :  1 - alpha x - gamma x^2 - delta x^3 >= 0
    bad, positive    y > 0  :  2 alpha - 2 alpha y - gamma y^2 - delta y^3 >= 0    (multiple zero / positive half of a pair)
    bad, negative    z < 0  :  -2 alpha z - gamma z^2 - delta z^3 >= 0              (negative half of an off-line pair)
Check: alpha = 2, gamma = -1, delta = 0 gives (x-1)^2, (y-2)^2, z^2 - 4z: their lemma, bound 2 - m2.
A cubic term with delta < 0 helps large positive eigenvalues but hurts large negative ones, so the negative eigenvalues
need a cap Z (|z| <= Z). Maximise alpha + gamma m2 + delta m3 by linear programming for several caps.
This is the commuting case only: a real proof must also handle P1 and Q' that do not commute (their von Neumann step).
Usage: python3 lemma3.py"""
import json, numpy as np, scipy.optimize as so
lr = {r['case'][:8]: r for r in json.load(open('longrun.json')) if r['window'] == 'indicator'}
wd = json.load(open('reach_k_width.json'))
CASES = {'full window (long run)': lr['long run']['m'], 'width 0.95 (inside the support range)': wd['0.95']['m'],
         'width 0.90': wd['0.9']['m']}
def solve(m, Z, deg=3, X=60.0):
    xs = np.linspace(0, X, 3001); ys = np.linspace(1e-3, X, 3001); zs = np.linspace(-Z, -1e-3, 1501)
    # variables v = (alpha, gamma, delta); constraints A v <= b
    A, b = [], []
    for x in xs: A.append([x, x*x, x**3]); b.append(1.0)                      # alpha x + gamma x^2 + delta x^3 <= 1
    for y in ys: A.append([-2 + 2*y, y*y, y**3]); b.append(0.0)               # 2a y + g y^2 + d y^3 - 2a <= 0
    for z in zs: A.append([2*z, z*z, z**3]); b.append(0.0)                    # 2a z + g z^2 + d z^3 <= 0
    A = np.array(A); b = np.array(b)
    if deg == 2: A = A[:, :2]
    c = -np.array([1.0, m[1], m[2]][:A.shape[1]])
    r = so.linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)]*A.shape[1], method='highs')
    return (float(-r.fun), r.x.tolist()) if r.success else (float('nan'), None)
out = []
for name, m in CASES.items():
    b2, v2 = solve(m, 50.0, deg=2)
    print(f"{name}: m2 {m[1]:.4f}, m3 {m[2]:.4f} | degree 2 (their lemma): {b2:.4f}", flush=True)
    for Z in (1.0, 2.0, 3.0, 4.0, 6.0, 10.0):
        b3, v = solve(m, Z)
        out.append(dict(case=name, Z=Z, bound2=b2, bound3=b3, coeffs=v))
        print(f"   negative eigenvalues capped at -{Z:g}: degree 3 gives {b3:.4f}  (alpha {v[0]:.3f}, gamma {v[1]:.3f}, delta {v[2]:.4f})", flush=True)
json.dump(out, open('lemma3.json', 'w'), indent=1)
