import sys, json, time, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside, design
w = 1.0; rng = np.random.default_rng(600)
def palindromic(n, w, tries=400):
    best = None
    for _ in range(tries):
        h = rng.uniform(2.0*w, 2.6*w, (n - 1)//2)
        gaps = np.concatenate([h, [rng.uniform(2.0*w, 2.6*w)] if (n - 1) % 2 else [], h[::-1]])
        x = np.concatenate([[0], np.cumsum(gaps)]); s = design.alias(x, w)
        if best is None or s < best[0]: best = (s, x)
    return best[1]
def split(Q, G):
    n = len(Q); J = np.eye(n)[::-1]
    E = np.vstack([(np.eye(n) + J)[i] for i in range((n + 1)//2)]); O = np.vstack([(np.eye(n) - J)[i] for i in range(n//2)])
    E = la.orth(E.T); O = la.orth(O.T)
    def rm(B):
        Qb, Gb = B.T @ Q @ B, B.T @ G @ B; return pside.room(Qb, Gb)
    off = max(np.abs(E.T @ Q @ O).max(), np.abs(E.T @ G @ O).max())
    return rm(E), rm(O), off, E.shape[1], O.shape[1]
rows = []
for T0 in [1000, 1500, 2000, 2500, 3000]:
    for rep in range(6):
        T = T0 + rng.uniform(0, 50); n = int(round(design.count_in_window(T, w))) + 1
        xs = palindromic(n, w); xu = design.designed_positions(n, w, rng)
        Qs, Gs = pside.build(xs, w, T); Qu, Gu = pside.build(xu, w, T)
        rfull = pside.room(Qs, Gs); re, ro, off, ne, no = split(Qs, Gs); ru = pside.room(Qu, Gu)
        rows.append(dict(T=float(T), n=n, sym_full=float(rfull), even=float(re), odd=float(ro), off=float(off), usual=float(ru), ne=ne, no=no))
        print(f'T {T:7.1f} n={n}: symmetric facet room {rfull:.4f} = min(even {re:.4f} [{ne}], odd {ro:.4f} [{no}]) '
              f'| off-block {off:.1e} | usual designed facet {ru:.4f}', flush=True)
json.dump(rows, open('blocks.json', 'w'), indent=1)
R = rows
print('max |room - min(blocks)|:', max(abs(r['sym_full'] - min(r['even'], r['odd'])) for r in R))
print('median room: symmetric', round(float(np.median([r['sym_full'] for r in R])), 4), '| usual', round(float(np.median([r['usual'] for r in R])), 4))
print('weakest: symmetric', round(min(r['sym_full'] for r in R), 4), '| usual', round(min(r['usual'] for r in R), 4))
print('weak block is odd in', sum(r['odd'] < r['even'] for r in R), 'of', len(R))
