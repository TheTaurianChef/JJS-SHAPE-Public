"""The value passed between the gaps (transfer test). Per zero gap k (heights 1000-1300): valley depth d_k = lowest room
inside the gap. Predict log d_k from a packet of numbers, scoring R^2 on held-out gaps (alternate blocks of 10 gaps):
 (a) the previous gap's depth (the value handed over); (b) the sizes of the nearby zero gaps, window w = 1, 3, 5, 7;
 (c) both. Linear least squares and nearest-neighbour (k = 7) regressors.
Usage: python3 transfer.py"""
import json, math, numpy as np
T, r = np.concatenate([np.load(f) for f in sorted(__import__('glob').glob('roomtrace_*.npy'))], axis=1)
o = np.argsort(T); T, r = T[o], r[o]
z = np.sort(np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)); z = z[(z > T[0] - 10) & (z < T[-1] + 10)]
g = np.diff(z)*np.log(((z[1:] + z[:-1])/2)/(2*math.pi))/(2*math.pi)          # normalised gaps
D, K = [], []
for k in range(len(z) - 1):
    m = (T >= z[k]) & (T < z[k+1])
    if m.sum() > 3: D.append(r[m].min()); K.append(k)
D, K = np.log(np.array(D)), np.array(K)
print(f"{len(D)} gaps with a valley depth, heights {T[0]:.0f}-{T[-1]:.0f}; depth median {np.exp(np.median(D)):.4f}")
def feats(kind, w):
    X = []
    for i, k in enumerate(K):
        f = []
        if kind in ('prev', 'both'): f.append(D[i-1] if i > 0 and K[i-1] == k - 1 else np.nan)
        if kind in ('gaps', 'both'): f += [g[k + j] if 0 <= k + j < len(g) else np.nan for j in range(-(w//2), w//2 + 1)]
        X.append(f)
    return np.array(X)
blk = (np.arange(len(D))//10) % 2 == 0
def score(X):
    ok = ~np.isnan(X).any(1); tr, te = ok & blk, ok & ~blk
    A = np.c_[X, np.ones(len(X))]; c = np.linalg.lstsq(A[tr], D[tr], rcond=None)[0]; pl = A[te] @ c
    Xs = (X - X[tr].mean(0))/X[tr].std(0); pk = []
    for i in np.nonzero(te)[0]:
        dd = np.sum((Xs[tr] - Xs[i])**2, 1); pk.append(D[tr][np.argsort(dd)[:7]].mean())
    r2 = lambda p: 1 - np.mean((D[te] - p)**2)/np.var(D[te])
    return r2(pl), r2(np.array(pk)), te.sum()
print(f"  {'packet':42s} {'numbers':>7} {'R2 linear':>10} {'R2 neighbours':>14}")
for name, kind, w in (("(a) previous gap's depth", 'prev', 0), ("(b) the gap itself", 'gaps', 1), ("(b) 3 nearby gaps", 'gaps', 3),
                      ("(b) 5 nearby gaps", 'gaps', 5), ("(b) 7 nearby gaps", 'gaps', 7), ("(c) previous depth + 5 nearby gaps", 'both', 5)):
    X = feats(kind, w); a, b, nte = score(X)
    print(f"  {name:42s} {X.shape[1]:7d} {a:10.2f} {b:14.2f}")
