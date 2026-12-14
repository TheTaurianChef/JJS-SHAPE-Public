"""Exchange rate: how much simple-zero share each extra unit of prime bandwidth buys (Jason Viera Sr.: "how do we break
through? Would widening the bandwidth work?"; option 2, "Number two").
Bandwidth B = the frequency budget sum |u_i| < B within which the primes supply the k-level correlations (today B = 2:
Montgomery for k = 2, Rudnick-Sarnak smoothed for general k). The k-th moment of a window of width w needs sum |u| up to
2w for k = 2, 3 and 4w for k = 4, so at budget B the 2- and 3-moment bounds may use width w <= B/2, the 4-moment bound
w <= B/4. All moments in one bound come from the same window (same matrix).
Long-run model (see longrun.py / hinge.py): kernel kappa_w(x) = sinc(w x) (indicator window of width w), sine-kernel
(GUE) statistics sampled with CUE matrices; exact check m2(w) = 1/w + w/3 (w <= 1), 1 + 1/(3 w^2) (w >= 1).
Bound: the lemma3.py scalar (commuting) model WITH double zeros and off-line pairs (bad positive / negative eigenvalues),
extended to degree 4, negative eigenvalues capped at -Z. For each budget and degree the best width <= the cap is used.
Model statement only: long-run statistics, commuting case.
Usage: python3 bandwidth.py   (writes bandwidth.json)"""
import json, math, numpy as np, scipy.optimize as so
from longrun import cue

rng = np.random.default_rng(11); N = 1200; SAMPLES = [cue(N, rng) for _ in range(5)]

def moments(w):
    out = []
    for x in SAMPLES:
        D = x[:, None] - x[None, :]; D = (D + N/2) % N - N/2
        lam = np.linalg.eigvalsh(np.sinc(w*D)); out.append([np.sum(lam**k)/N for k in range(1, 5)])
    out = np.array(out); return out.mean(0), out.std(0, ddof=1)/math.sqrt(len(out))

def m2_exact(w): return 1/w + w/3 if w <= 1 else 1 + 1/(3*w*w)

def solve(m, deg, Z=4.0, X=60.0):
    """max alpha + c2 m2 + ... + c_deg m_deg over certificates g(t) = alpha t + c2 t^2 + ... with
       simple x >= 0: g(x) <= 1;  bad y > 0: g(y) - 2 alpha + ... see lemma3.py (degree 2: their Lemma 3.2)."""
    xs = np.linspace(0, X, 3001); ys = np.linspace(1e-3, X, 3001); zs = np.linspace(-Z, -1e-3, 1501)
    P = lambda t: np.stack([t**k for k in range(1, deg + 1)], 1)
    A1 = P(xs); b1 = np.ones(len(xs))                                    # g(x) <= 1
    A2 = P(ys); A2[:, 0] = -2 + 2*ys; b2 = np.zeros(len(ys))              # 2a y + ... - 2a <= 0
    A3 = P(zs); A3[:, 0] = 2*zs; b3 = np.zeros(len(zs))                   # 2a z + ... <= 0
    A = np.vstack([A1, A2, A3]); b = np.concatenate([b1, b2, b3])
    c = -np.array([1.0] + [m[k] for k in range(1, deg)])
    r = so.linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)]*deg, method='highs')
    return max(0.0, float(-r.fun)) if r.success else float('nan')

BUDGETS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
if __name__ == "__main__":
    widths = sorted({round(f*B/d, 4) for B in BUDGETS for d in (2, 4) for f in (0.6, 0.8, 1.0)})
    M = {}
    for w in widths:
        m, se = moments(w); M[w] = (m, se)
        print(f"width {w:.3f}: m2 {m[1]:.4f} (exact {m2_exact(w):.4f}) m3 {m[2]:.4f} m4 {m[3]:.4f} (+- {se[3]:.4f})", flush=True)
    rows = []
    print("\nbudget B | best share guaranteed: 2 moments | 3 moments | 4 moments   (today B = 2)")
    for B in BUDGETS:
        row = dict(B=B)
        for deg, cap in ((2, B/2), (3, B/2), (4, B/4)):
            best = (0.0, None)
            for w in widths:
                if w <= cap + 1e-9:
                    v = solve(M[w][0], deg); best = max(best, (v, w), key=lambda t: t[0])
            row[f'deg{deg}'] = best[0]; row[f'w{deg}'] = best[1]
        # cap sensitivity for degree 3 and 4 at the chosen widths
        row['deg3_Z'] = {Z: solve(M[row['w3']][0], 3, Z) for Z in (1.0, 2.0, 6.0, 10.0)} if row['w3'] else None
        row['deg4_Z'] = {Z: solve(M[row['w4']][0], 4, Z) for Z in (1.0, 2.0, 6.0, 10.0)} if row['w4'] else None
        rows.append(row)
        print(f"  B = {B:3.1f} | {row['deg2']:.3f} (w {row['w2']}) | {row['deg3']:.3f} (w {row['w3']}) | "
              f"{row['deg4']:.3f} (w {row['w4']})", flush=True)
    json.dump(dict(moments={str(w): [M[w][0].tolist(), M[w][1].tolist()] for w in widths}, rows=rows),
              open('bandwidth.json', 'w'), indent=1)
