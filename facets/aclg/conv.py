from qw2 import build
import numpy as np, sys
from scipy.linalg import eigh
l2 = float(sys.argv[1])
for f in map(float, sys.argv[2:]):
    N = int(f*l2 + 40); E, O, _, _ = build(l2, N)
    e = eigh(E, eigvals_only=True); o = eigh(O, eigvals_only=True); m = int(l2)
    print(f"l^2={l2} N={N}: even eps(l2+1)={e[m]:.4f} odd eps(l2)={o[m-1]:.4f} | even {e[m-3:m+2].round(4)} odd {o[m-4:m+1].round(4)}", flush=True)
