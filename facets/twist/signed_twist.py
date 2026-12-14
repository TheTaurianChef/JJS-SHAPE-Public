"""Past the wall with a signed twist (2026-12-14, Jason Viera Sr.: "then let's get past the wall"; his mirror picture).
Rank-trace with an indefinite metric S: for G = sum m v v* (PSD, rank = # distinct zeros) and ANY Hermitian S,
A = G^(1/2) S G^(1/2) is Hermitian of rank <= rank G, so  rank G >= tr(GS)^2 / tr(GSGS).
With S a Fourier multiplier, tr(GSGS) = sum m m' |K(rho - rho')|^2: kernel r = |K|^2 >= 0 (squared moduli: no complex-shift
sign problem), r^ = autocorrelation of K^, and K^ = window x S-symbol can be SIGNED, so r^ can dip negative past the wall
(complex_window.py showed plain feelers, S = I, never can).
Far-off zeros self-normalise in the ratio if the mirrored pair's own weight E(v) = int K^(t) cosh(4 pi t v) dt stays >= K(0)
for all offsets v. An EVEN K^ cannot do both (top of r^ = K^(A/2) K^(-A/2) > 0); an ASYMMETRIC K^ can:
K^(A/2) > 0 > K^(-A/2) makes r^ < 0 at the top while the pair's even part stays positive.
Model SDP (Shor relaxation, k = K^ on a grid of [-A/2, A/2], X ~ k k^T): minimise C = r^(0) + 2 int_0^1 a r^(a) da
s.t. r(0) = (int k)^2 = 1, r^ <= 0 on (1, A], and (optionally) E(v) >= 1 for v in [0, 6]. Implied Montgomery share 2 - C.
Usage: python3 signed_twist.py"""
import json, numpy as np, cvxpy as cp

def run(A, far, J=14, nu=2001):
    # smooth basis on [-A/2, A/2]: cos(2 pi j t/A), j = 0..J, and sin(2 pi j t/A), j = 1..J (sin allows ASYMMETRY);
    # r^(alpha) = int K^(t) K^(t - alpha) dt by quadrature (a grid basis aliases and inflates the share)
    t = np.linspace(-A/2, A/2, nu); dt = t[1]-t[0]; wt = np.full(nu, dt); wt[0] = wt[-1] = dt/2
    def basis(x):
        inside = (np.abs(x) <= A/2 + 1e-12)
        cols = [np.cos(2*np.pi*j*x/A) for j in range(J+1)] + [np.sin(2*np.pi*j*x/A) for j in range(1, J+1)]
        return np.array(cols)*inside
    B = basis(t); nb = B.shape[0]
    na = int(160*A) + 1; al = np.linspace(0, A, na); ha = al[1]-al[0]; wa = np.full(na, ha); wa[0] = wa[-1] = ha/2
    Ms = []
    for a in al:
        Mt = (B*wt) @ basis(t - a).T; Ms.append((Mt + Mt.T)/2)
    mass = B @ wt                                  # int K^ = mass . c
    c = cp.Variable(nb); X = cp.Variable((nb, nb), symmetric=True)
    Y = cp.bmat([[np.ones((1, 1)), cp.reshape(c, (1, nb), order='C')], [cp.reshape(c, (nb, 1), order='C'), X]])
    cons = [Y >> 0, mass @ c == 1, cp.trace(np.outer(mass, mass) @ X) == 1]
    obj = cp.trace(Ms[0] @ X)
    for i, a in enumerate(al[1:], 1):
        if a <= 1 + 1e-12: obj += 2*a*wa[i]*cp.trace(Ms[i] @ X)
        else: cons.append(cp.trace(Ms[i] @ X) <= 0)
    if far:
        for v in np.linspace(0.05, 6, 120):
            g = ((np.cosh(4*np.pi*t*v) - 1)/np.cosh(2*np.pi*A*v))
            cons.append(((B*wt) @ g) @ c >= 0)
    pr = cp.Problem(cp.Minimize(obj), cons); pr.solve(solver=cp.CLARABEL)
    ev = np.sort(np.linalg.eigvalsh(X.value))[::-1]
    K = c.value @ B
    asym = float(np.abs(K - K[::-1]).max()/np.abs(K).max())
    return 2 - pr.value, ev[1]/ev[0], K[0], K[-1], asym

out = []
for A in (1.0, 1.5, 2.0):
    for far in (False, True):
        s, r2, left, right, asym = run(A, far)
        lab = 'with far-zero safety' if far else 'no far-zero constraint'
        print(f"A = {A}, {lab:24s}: share bound {s:.5f}; 2nd/1st eigenvalue {r2:.1e}; K^ ends {left:+.3f} / {right:+.3f}; asymmetry {asym:.2f}", flush=True)
        out.append(dict(A=A, far=far, share=s, rank_ratio=r2, left=left, right=right, asym=asym))
json.dump(out, open('signed_twist.json', 'w'), indent=1)
