"""Open step (b) from NEXT-SESSION.md (lead check of Jason Viera Sr.'s "wall as a prime" idea): a feeler construction whose
test-function transform goes NEGATIVE past the edge while the on-line simple-zero blocks stay PSD, e.g. a complex window.

CLAIM (Bochner / Wiener-Khinchin): impossible in the rank-trace framework, complex or not.
G = sum_rho m_rho v_rho v_rho^*  (feeler vectors v_gamma, any complex construction). The 2nd moment is
   tr G^2 = sum_{rho, rho'} m m' |<v_rho, v_rho'>|^2,
so the pair kernel is kappa(gamma, gamma') = |<v_gamma, v_gamma'>|^2 = <w_gamma, w_gamma'> with w = v (x) conj(v).
Averaged over position (long run), kappa_bar(t) = avg_gamma <w_gamma, w_{gamma+t}> is an autocorrelation, hence a
positive-definite function of t, hence its transform is >= 0 at EVERY frequency (Bochner). In the translation-covariant
(Gabor) case: kappa = |k|^2 with k positive definite, so kappa^ = k^ * k^ (autocorrelation of k^ >= 0) >= 0.
A complex window changes the phases of v but not the fact that tr G^2 is a sum of squared overlaps. So the transform
can never be negative past the edge, and F >= 0 past the edge can never be used. Higher traces tr G^k are no different
for this purpose (they are the moments, already shown not to help at k = 3).
The CGdL gain comes from a DIFFERENT positivity: Montgomery's count needs the test function >= 0 in PHYSICAL space
(drop off-diagonal pairs), leaving its transform free past 1. That inequality counts zeros at real heights gamma - gamma',
i.e. needs RH (or a thin-box argument for off-line zeros) = obstacle (a), not (b).

Numerical check: random complex feeler families (Gabor grids with chirped / random complex windows, and fully random
smooth complex families), kappa_bar and its transform; report the most negative transform value found, normalised.
Usage: python3 complex_window.py"""
import json, numpy as np
rng = np.random.default_rng(11)
X = np.linspace(-12, 12, 1201); dx = X[1] - X[0]

def gabor_family(window, a_step=0.5, b_vals=np.linspace(-3, 3, 13), centers=np.arange(-6, 6.01, 0.5)):
    # v_gamma[j,k] = window(gamma - a_j) e^{i b_k gamma}; evaluate on the grid of gamma = X
    V = [window(X - a)[:, None]*np.exp(1j*np.outer(X, b_vals)) for a in centers]
    return np.concatenate(V, axis=1)                               # rows: gamma, cols: feeler index

def random_family(n_feat=40):
    # smooth random complex vector-valued function of gamma
    M = rng.standard_normal((n_feat, 30)) + 1j*rng.standard_normal((n_feat, 30))
    freqs = rng.uniform(-2, 2, 30); env = np.exp(-(X/8)**2)
    basis = env[:, None]*np.exp(2j*np.pi*np.outer(X, freqs))
    return basis @ M.T

def kappa_transform(V):
    K = np.abs(V.conj() @ V.T)**2                                  # kappa(gamma, gamma')
    n = len(X); lags = np.arange(-(n - 1), n)                              # all lags (no truncation)
    kb = np.array([np.sum(np.diagonal(K, offset=l))/n for l in lags])   # biased autocorrelation (exactly PSD)
    ft = np.real(np.fft.fft(np.fft.ifftshift(kb)))
    return ft.min()/ft.max()

windows = {
  'real Gaussian': lambda x: np.exp(-x**2),
  'chirped Gaussian e^{i 2 x^2}': lambda x: np.exp(-x**2 + 2j*x**2),
  'complex two-bump': lambda x: np.exp(-(x - 1)**2) + (0.3 + 0.9j)*np.exp(-(x + 1)**2),
  'odd complex': lambda x: x*np.exp(-x**2)*np.exp(1j*1.7*x),
}
res = {}
for name, w in windows.items():
    r = kappa_transform(gabor_family(w)); res[name] = r; print(f"  Gabor, {name:32s} min transform / max = {r:+.2e}", flush=True)
worst = min(kappa_transform(random_family()) for _ in range(20)); res['random complex families (20), worst'] = worst
print(f"  random smooth complex families (20), most negative min/max = {worst:+.2e}")
json.dump(res, open('complex_window.json', 'w'), indent=1)
