"""Use what is KNOWN about pair correlation past the edge, instead of crossing it (Jason Viera Sr.: "consider the wall
itself as a prime of its own ... you already know it ... look from the outside and consider it as a thing that just
exists").
Montgomery's method: for r >= 0 on R with r(0) = 1,  sum_gamma m_gamma <= sum_{gamma, gamma'} r((gamma - gamma') L)
                                                                     = N int F(alpha) r^(alpha) d alpha,
so simple share >= 2 - int F r^.  Known: F = delta-like mass 1 at alpha = 0, plus |alpha| on [-1, 1].
Past the edge (|alpha| > 1) only known facts are used:
  (a) nothing: r^ supported in [-1, 1]  -> classical optimum, Montgomery-Taylor 2 - 1.32750 = 0.67250
  (b) F >= 0 (under RH: Mueller / Heath-Brown; unconditional form: Baluyot-Goldston-Suriajaya-Turnage-Butterbaugh,
      Theorem 1): allow r^ <= 0 past 1 and drop that part -> the Chirre-Goncalves-de Laat idea (they report 67.92%
      simple under RH)
  (c) also F(alpha) >= 3/2 - alpha on (1, 3/2) (the known lower bound past the edge): where r^ <= 0,
      int F r^ <= int (3/2 - alpha) r^
SDP: r >= 0 with r^ supported in [-A, A]  <=>  r^ = sum of autocorrelations g * g~ with g on [-A/2, A/2]
(Fejer-Riesz / Krein); g in an even cosine basis, X = PSD Gram of coefficients, r^(alpha) = tr(X M(alpha)).
Usage: python3 beyond_edge.py   (writes beyond_edge.json)"""
import json, numpy as np, cvxpy as cp

def mats(A, nb, alphas, nu=4001):
    u = np.linspace(-A/2, A/2, nu); wu = np.full(nu, u[1] - u[0]); wu[0] = wu[-1] = wu[0]/2
    phi = lambda x: np.where(np.abs(x) <= A/2 + 1e-12, np.cos(2*np.pi*np.outer(np.arange(nb), x)/A), 0.0)
    P = phi(u)
    Ms = [(P*wu) @ phi(u - al).T for al in alphas]                 # (g*g~)(alpha) for g = sum c_k phi_k
    Ms = [(M + M.T)/2 for M in Ms]
    mass = P @ wu; return Ms, np.outer(mass, mass)

def solve(A, case='b', nb=28, na=None):
    na = na or int(160*A) + 1
    al = np.linspace(0, A, na); h = al[1] - al[0]; wa = np.full(na, h); wa[0] = wa[-1] = h/2
    Ms, Mm = mats(A, nb, al)
    obj = Ms[0].copy()                                             # delta mass: r^(0)
    for i, a in enumerate(al):
        if a <= 1 + 1e-12: obj += 2*a*wa[i]*Ms[i]                   # 2 int_0^1 a r^(a)
        elif case == 'c' and a < 1.5: obj += 2*(1.5 - a)*wa[i]*Ms[i]
    X = cp.Variable((nb, nb), PSD=True)
    cons = [cp.trace(Mm @ X) == 1]                                 # r(0) = (int g)^2 = 1
    cons += [cp.trace(Ms[i] @ X) <= 0 for i, a in enumerate(al) if a > 1 + 1e-12]   # r^ <= 0 past the edge
    pr = cp.Problem(cp.Minimize(cp.trace(obj @ X)), cons); pr.solve(solver=cp.CLARABEL)
    return 2 - pr.value

if __name__ == "__main__":
    out = []
    v = solve(1.0, 'a'); out.append(dict(case='a', A=1.0, share=v))
    print(f"(a) edge only, support [-1,1]:                         simple share >= {v:.5f}  (Montgomery-Taylor 0.67250)", flush=True)
    for case, lab in (('b', '+ F >= 0 past the edge'), ('c', '+ F >= 3/2 - alpha on (1, 3/2)')):
        for A in (1.5, 2.0, 3.0):
            v = solve(A, case); out.append(dict(case=case, A=A, share=v))
            print(f"({case}) {lab:32s} support [-{A},{A}]: simple share >= {v:.5f}", flush=True)
    json.dump(out, open('beyond_edge.json', 'w'), indent=1)
