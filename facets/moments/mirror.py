"""Jason Viera Sr.'s mirror idea (2026-12-14): "take a value on the other side of the wall and represent it as the wall
minus its value", i.e. continue Montgomery's form factor F(alpha) past the wall alpha = 1 by reflecting the known part.
Known (Montgomery, under RH): F(alpha) = |alpha| (plus the spike at 0) for |alpha| <= 1. Unknown past 1.
Continuations tested on 1 < |alpha| < 2 (F = 1 beyond 2):
  flat   F = 1                          (the pair-correlation conjecture; exact for random matrices)
  even   F(1+x) = F(1-x)     -> 2 - |alpha|   (mirror about the wall)
  odd    F(1+x) = 2F(1) - F(1-x) -> |alpha|   ("the wall minus its value": point reflection through (1, 1))
Tests: (1) pair-correlation density R2(x) = 1 + int (F - 1) e(alpha x) d alpha must be >= 0 (it is a density of pairs);
(2) the simple-zero share it would give via Montgomery's Fejer argument with bandwidth A (r^ = (1/A)(1-|a|/A)_+):
    mean multiplicity <= 1/A + int_{|a|<A} F_smooth r^,  share >= 2 - that;
(3) random-matrix check: CUE form factor past 1, sampled.   Usage: python3 mirror.py"""
import json, numpy as np
CONT = {'flat': lambda a: np.where(a <= 1, a, 1.0),
        'even (mirror about the wall)': lambda a: np.where(a <= 1, a, np.where(a <= 2, 2 - a, 1.0)),
        'odd (wall minus its value)': lambda a: np.where(a <= 1, a, np.where(a <= 2, a, 1.0))}

def R2(Fs, x):
    a = np.linspace(0, 2, 40001); g = Fs(a) - 1
    return np.array([1 + 2*np.trapezoid(g*np.cos(2*np.pi*a*xx), a) for xx in x])

def share(Fs, A):
    a = np.linspace(0, A, 200001); rh = (1/A)*(1 - a/A)
    return 2 - (1/A + 2*np.trapezoid(Fs(a)*rh, a))

def cue_formfactor(n=400, samples=200, alphas=(0.5, 1.25, 1.5, 1.75), seed=3):
    rng = np.random.default_rng(seed); out = {al: [] for al in alphas}
    for _ in range(samples):
        Z = (rng.standard_normal((n, n)) + 1j*rng.standard_normal((n, n)))/np.sqrt(2)
        Q, R = np.linalg.qr(Z); Q = Q*(np.diag(R)/abs(np.diag(R)))
        th = np.angle(np.linalg.eigvals(Q))
        for al in alphas:
            k = int(round(al*n)); out[al].append(abs(np.exp(1j*k*th).sum())**2/n)   # = min(al, 1) on average
    return {al: (float(np.mean(v)), float(np.std(v)/np.sqrt(len(v)))) for al, v in out.items()}

if __name__ == "__main__":
    res = {}; x = np.linspace(0, 3, 601)
    for name, Fs in CONT.items():
        r = R2(Fs, x); res[name] = dict(R2_min=float(r.min()), x_at_min=float(x[r.argmin()]), R2_at_0=float(r[0]),
                                        share={A: float(share(Fs, A)) for A in (1.0, 1.25, 1.5, 1.75, 2.0)})
        print(f"{name:30s} min R2 = {r.min():+.4f} at x = {x[r.argmin()]:.3f};  share A=1,1.25,1.5,1.75,2: "
              + ", ".join(f"{v:.4f}" for v in res[name]['share'].values()), flush=True)
    cf = cue_formfactor(); res['cue_formfactor'] = {str(k): v for k, v in cf.items()}
    print("CUE form factor (200 x 400):", ", ".join(f"alpha {k}: {m:.3f} +- {s:.3f}" for k, (m, s) in cf.items()))
    json.dump(res, open('mirror.json', 'w'), indent=1)
