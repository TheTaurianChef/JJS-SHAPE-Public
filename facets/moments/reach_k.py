"""Which higher moments can the primes reach? (Jason Viera Sr.: "Yes" -> get the 3rd and 4th moments from the primes.)
tr G^k is a k-level correlation sum over zeros with the cyclic test function F = prod_i kappa(x_i - x_{i+1}),
kappa = Fourier transform of the window psi on [-1/2, 1/2]. Writing kappa(x) = int psi(s) e^{2 pi i x s} ds, the frequency
attached to x_i is u_i = s_i - s_{i-1} (|s_i| <= 1/2), so sum |u_i| <= k for even k and <= k - 1 for odd k.
Known prime-side evaluations of n-level correlations (Montgomery for n = 2; Rudnick-Sarnak for n >= 2) need
sum |u_i| < 2 (in this normalisation Montgomery's pair-correlation range is |u| <= 1, i.e. sum |u| <= 2).
  k = 2: sum <= 2  (Montgomery's range, the boundary: what Alpoge-Furman use)
  k = 3: sum <= 2  (the same boundary)
  k = 4: sum <= 4  (twice too far for the full window)
So the 3rd moment sits at the same boundary as the 2nd, while the 4th would need a window half as wide.
This script measures what a bound using ONLY moments 1-3 gives. An odd-degree polynomial cannot stay <= 1 on the whole
line, so the 3-moment bound uses g(x) <= 1 on [0, lam_max] (all eigenvalues are >= 0 when the zeros are on the line; off-line
zeros and the size of lam_max have to be handled in the proof). Usage: python3 reach_k.py"""
import json, numpy as np, scipy.optimize as so

def bound(m, deg, lo, hi):
    xs = np.linspace(lo, hi, 6001); A = np.stack([xs**k for k in range(1, deg + 1)], 1)
    r = so.linprog(-np.array(m[:deg]), A_ub=A, b_ub=np.ones(len(xs)), bounds=[(None, None)]*deg, method='highs')
    return float(-r.fun) if r.success else float('nan')
out = []
lr = json.load(open('longrun.json'))
for r in lr:
    if r['window'] != 'indicator': continue
    m = r['m']; hi = 1.05*r['lam_max']
    b2 = 2*m[0] - m[1]; b3 = bound(m, 3, 0.0, hi); b4 = r['bound4']
    out.append(dict(case=r['case'], b2=b2, b3=b3, b4=b4, lam_max=r['lam_max']))
    print(f"  {r['case'][:48]:48s} largest eigenvalue {r['lam_max']:.2f} | 2 moments {b2:.3f} | 3 moments {b3:.3f} | 4 moments {b4:.3f}")
tr = json.load(open('tiles_run.json'))
for r in tr['tiles']:
    m = r['m']; hi = 1.05*r['lam_max']; b3 = bound(m, 3, 0.0, hi)
    out.append(dict(case=f"tile {int(r['T'])}", b2=r['bound2'], b3=b3, b4=r['bound4'], lam_max=r['lam_max']))
    print(f"  tile [{int(r['T']):,}, {int(2*r['T']):,}]{'':28s} largest eigenvalue {r['lam_max']:.2f} | 2 moments {r['bound2']:.3f} | 3 moments {b3:.3f} | 4 moments {r['bound4']:.3f}")
json.dump(out, open('reach_k.json', 'w'), indent=1)
