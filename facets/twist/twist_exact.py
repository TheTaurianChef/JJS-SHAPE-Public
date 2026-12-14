"""Exact check of signed_twist.py (2026-12-14, Jason Viera Sr.: "continue down the rabbit hole").
The signed-twist class (r = |K|^2, K^ real on [-A/2, A/2]) is the whole Chirre-Goncalves-de Laat class (Fejer-Riesz), so
its optimum cannot beat their published 67.92% (under RH): the SDP's 0.6827 must be relaxation/grid slack.
Here: optimise K^ DIRECTLY (rank 1, exact), r^ = K^ * K^ on a fine grid, penalty for r^ > 0 past 1 and for the far-zero
weight int K^ (cosh(4 pi t v) - 1) < 0; report the share 2 - C with max violations. Usage: python3 twist_exact.py"""
import json, numpy as np, scipy.optimize as so
def setup(A, J=14, nu=1201):
    t = np.linspace(-A/2, A/2, nu); dt = t[1]-t[0]
    B = np.array([np.cos(2*np.pi*j*t/A) for j in range(J+1)] + [np.sin(2*np.pi*j*t/A) for j in range(1, J+1)])
    return t, dt, B
def stats(c, A, t, dt, B, vs):
    K = c @ B; K = K/(K.sum()*dt)                          # K(0) = int K^ = 1
    r = np.correlate(K, K, 'full')*dt                       # r^ at lags (-nu+1..nu-1)*dt
    lag = (np.arange(len(r)) - (len(K)-1))*dt
    pos = lag >= -1e-12; a = lag[pos]; rp = r[pos]
    inner = a <= 1 + 1e-12
    w = np.full(inner.sum(), dt); w[0] = 0
    C = rp[0] + 2*np.sum(w*a[inner]*rp[inner])
    viol = max(0.0, rp[~inner].max()) if (~inner).any() else 0.0
    far = min(np.sum(K*(np.cosh(4*np.pi*t*v)-1))*dt/np.cosh(2*np.pi*A*v) for v in vs)
    return C, viol, far, K
def solve(A, far_on, seed=0):
    t, dt, B = setup(A); vs = np.linspace(0.05, 6, 60)
    rng = np.random.default_rng(seed); best = None
    for start in range(4):
        c = rng.standard_normal(B.shape[0])*0.2; c[0] = 1.0
        for mu in (1e2, 1e4, 1e6, 1e8):
            def f(c):
                C, viol, far, K = stats(c, A, t, dt, B, vs)
                # penalise all positive r^ past 1, not just the max
                r = np.correlate(K, K, 'full')*dt; lag = (np.arange(len(r)) - (len(K)-1))*dt
                pen = np.sum(np.maximum(r[lag > 1], 0)**2)
                if far_on: pen += min(far, 0)**2*100
                return C + mu*pen
            c = so.minimize(f, c, method='L-BFGS-B', options={'maxiter': 3000}).x
        C, viol, far, K = stats(c, A, t, dt, B, vs)
        if viol < 1e-5 and (not far_on or far > -1e-6) and (best is None or C < best[0]):
            best = (C, viol, far, K[0], K[-1])
    return best
out = []
print("Published: Montgomery-Taylor 0.67250 (A = 1); CGdL 67.92% (best over the class, under RH)", flush=True)
for A in (1.0, 1.5, 2.0):
    for far_on in (False, True):
        b = solve(A, far_on)
        lab = 'with far-zero safety' if far_on else 'no safety constraint'
        if b is None: print(f"A = {A}, {lab}: no feasible point found", flush=True); continue
        C, viol, far, l, r = b
        print(f"A = {A}, {lab:20s}: share {2-C:.5f} (distinct >= 1/C = {1/C:.4f}); max r^ past 1 {viol:.1e}; "
              f"far weight min {far:+.2e}; K^ ends {l:+.3f}/{r:+.3f}", flush=True)
        out.append(dict(A=A, far=far_on, share=2-C, distinct=1/C, viol=viol, far_min=far))
json.dump(out, open('twist_exact.json', 'w'), indent=1)
