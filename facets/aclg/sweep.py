from qw2 import build
import numpy as np, json, math
from scipy.linalg import eigh
out = {}
for l2 in (5, 9, 13, 22, 50, 100, 169):
    r = {}
    for N in (int(5*l2 + 40), int(10*l2 + 80)):
        E, O, _, _ = build(l2, N); e = eigh(E, eigvals_only=True); o = eigh(O, eigvals_only=True); m = l2
        r[N] = dict(edge_even=e[m-1], cf_even=e[m], tr_odd=o[m-2], cf_odd=o[m-1], n_even=int(np.sum(e < 1e-3)), n_odd=int(np.sum(o < 1e-3)))
    (N1, a), (N2, b) = r.items()
    ext = {k: (N2*b[k] - N1*a[k])/(N2 - N1) for k in ('edge_even', 'cf_even', 'tr_odd', 'cf_odd')}   # 1/N Richardson
    out[l2] = dict(N=[N1, N2], raw=b, extrap=ext)
    print(f"l^2={l2:4d} N={N2}: even edge {b['edge_even']:.4f}->{ext['edge_even']:.4f}  CF {b['cf_even']:.4f}->{ext['cf_even']:.4f} (x lambda {ext['cf_even']*math.sqrt(l2):.2f}) | odd transitional {b['tr_odd']:.4f}->{ext['tr_odd']:.4f}  CF {b['cf_odd']:.4f}->{ext['cf_odd']:.4f} | tiny {b['n_even']}/{b['n_odd']}", flush=True)
json.dump(out, open('sweep.json', 'w'), indent=1, default=float)
