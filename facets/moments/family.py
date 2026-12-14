"""Family average (2026-12-14, Jason Viera Sr.: "change the way we look at zeros beyond T" -> average over a family).
Literature: for Dirichlet L-functions averaged over characters and moduli the pair correlation is known past the wall:
|alpha| < 2 under GRH (Ozluk; Chandee-Lee-Liu-Radziwill 2014 for primitive characters, 11/12 simple; Sono 2016, 93.22%);
unconditionally Alpoge-Furman Remark 7.2 (arXiv:2608.13637) get 0.811 simple on the line with bandwidth 3/2.
Check that our machinery reproduces these: Montgomery-Taylor problem at support A, F = delta + min(|alpha|, 1):
   share = 2 - min_r  int F r^ / r(0),  r >= 0 with r^ supported in [-A, A]  (r = |h|^2, h^ on [-A/2, A/2]).
Quadratic form in h^ on a grid; optimum = 2 - 1/(1^T Q^-1 1).   Usage: python3 family.py"""
import json, numpy as np
def mt_share(A, n=600):
    u = np.linspace(-A/2, A/2, n); du = u[1] - u[0]
    D = np.abs(u[:, None] - u[None, :]); Fm = np.minimum(D, 1.0)
    # int F r^ with r^ = h^ * h^ : delta part = int |h^|^2 (diagonal u = v), smooth part = sum h(u) h(v) min(|u-v|, 1)
    Q = np.diag(np.full(n, du)) + Fm*du*du
    w = np.linalg.solve(Q, np.full(n, du))                       # r(0) = (int h^)^2 = (du * sum h)^2
    return 2 - 1/(np.full(n, du) @ w)
def fejer_share(A): return 1 - 1/(3*A**2)
rows = []
for A in (1.0, 1.5, 2.0):
    s = mt_share(A); rows.append(dict(A=A, optimal=s, fejer=fejer_share(A)))
    print(f"support A = {A}: optimal (Montgomery-Taylor) {s:.4f}   Fejer {fejer_share(A):.4f}", flush=True)
json.dump(rows, open('family.json', 'w'), indent=1)
