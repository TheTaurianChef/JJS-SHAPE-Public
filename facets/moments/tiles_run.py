"""Tiled run of the rank count (Jason Viera Sr.: "take our windows and tile the windows so that it covers the entire run";
"Yes."). Tiles [T, 2T] back to back from 1,000 upward. In each tile: the Alpoge-Furman matrix G (d feelers alpha_k =
T + 2 pi k/L, window phi with the smooth cutoff, indicator psi), built from the true zeros (Hardy's wave). The matrix is
banded (phihat decays), so it is kept sparse and its moments are traces of sparse products:
  m1 = tr G/N, m2 = ||G||^2/N, m3 = tr G^3/N, m4 = ||G^2||^2/N   (N = zeros in [T, 2T]).
Count of simple on-line zeros guaranteed by each level: 2 moments -> (2 m1 - m2) N (their bound), 4 moments -> best
polynomial g (g(0) = 0, g <= 1) applied to (m1..m4) times N. Counts add up over the tiles; compared with the true count.
This is the zero side (what the moments ARE); a proof needs them from the prime side. Usage: python3 tiles_run.py [top]"""
import json, math, os, sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from potential import make_phihat, WINDOWS, best_poly
_here = os.getcwd(); _m = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mollify'); sys.path.insert(0, _m); os.chdir(_m)
from hardysteer import zeros_from_Z
os.chdir(_here)
TOP = float(sys.argv[1]) if len(sys.argv) > 1 else 128000.0
CUT = 30.0                                                   # feelers farther than this from a zero get ~0 (phihat tail)

def zeros(lo, hi):
    out = [zeros_from_Z(a, min(a + 400.0, hi)) for a in np.arange(lo, hi, 400.0)]
    z = np.unique(np.round(np.concatenate(out), 6)); return z[(z >= lo) & (z < hi)]

def tile(T, psi):
    L = math.log(T/(2*math.pi)); d = int(L*T/(2*math.pi)); h = 2*math.pi/L
    gz = zeros(T - math.sqrt(T), 2*T + math.sqrt(T)); N = int(np.sum((gz >= T) & (gz < 2*T)))
    ph, a = make_phihat(L, psi)
    rows, cols, vals = [], [], []
    for i, g in enumerate(gz):
        k0 = max(0, int(math.ceil((g - CUT - T)/h))); k1 = min(d - 1, int(math.floor((g + CUT - T)/h)))
        if k1 < k0: continue
        ks = np.arange(k0, k1 + 1); rows.append(np.full(len(ks), i)); cols.append(ks); vals.append(ph(g - (T + h*ks)))
    V = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(gz), d))
    G = (V.T @ V).tocsr()/(a*L*L); G2 = G @ G
    m = [G.diagonal().sum()/N, G.multiply(G).sum()/N, G.multiply(G2).sum()/N, G2.multiply(G2).sum()/N]
    lmax = float(spl.eigsh(G, k=1, which='LA', return_eigenvectors=False)[0])
    b4, _ = best_poly(m, 4, max(3.0, 1.05*lmax))
    return dict(T=T, L=L, d=d, N=N, m=[float(x) for x in m], lam_max=lmax, bound2=float(2*m[0] - m[1]), bound4=float(b4))

out = []; tot = {'N': 0, 'c2': 0.0, 'c4': 0.0}
print(f"tiles [T, 2T] from 1,000 to {2*TOP:,.0f}, indicator window, true zeros", flush=True)
T = 1000.0
while T <= TOP:
    r = tile(T, WINDOWS['indicator']); out.append(r)
    tot['N'] += r['N']; tot['c2'] += r['bound2']*r['N']; tot['c4'] += r['bound4']*r['N']
    print(f"  [{T:,.0f}, {2*T:,.0f}]: {r['N']} zeros, d = {r['d']} | ||G||^2/N {r['m'][1]:.3f} | share guaranteed: 2 moments "
          f"{r['bound2']:.3f}, 4 moments {r['bound4']:.3f} | running total: {tot['N']} zeros, 2 moments {tot['c2']/tot['N']:.3f}, "
          f"4 moments {tot['c4']/tot['N']:.3f}", flush=True)
    json.dump(dict(tiles=out, total=tot), open('tiles_run.json', 'w'), indent=1)
    T *= 2
