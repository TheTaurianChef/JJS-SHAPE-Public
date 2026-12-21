# Dream cube: 3x3 faces of 9 consecutive primes; determinant as the face's "calculation". Real vs fake primes.
import numpy as np, json
N = 2_000_000
sv = np.ones(N+1, bool); sv[:2] = False
for i in range(2, int(N**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv)[0]
rng = np.random.default_rng(3)
def fake():
    n = np.arange(5, N+1); n = n[(n % 6 == 1) | (n % 6 == 5)]
    return np.concatenate([[2, 3], n[rng.random(len(n)) < 3/np.log(n)]])
def faces(pr):
    m = len(pr)//9*9; return pr[:m].reshape(-1, 3, 3).astype(float)
def stats(pr):
    F = faces(pr); d = np.round(np.linalg.det(F))
    g = np.diff(pr[:len(F)*9]).reshape(-1)  # gaps
    mg = np.array([np.mean(np.diff(f.ravel())) for f in F])
    z = np.mean(d == 0); dn = d/mg**3   # det is cubic in gap size
    return dict(n=len(F), zero=float(z), pos=float(np.mean(d > 0)), med_abs_norm=float(np.median(np.abs(dn))),
                mean_norm=float(np.mean(dn)), q90=float(np.quantile(np.abs(dn), .9)), dets=d[:60].tolist())
# whole numbers: det of consecutive integers
I = np.arange(1, 9*1000+1).reshape(-1, 3, 3).astype(float); print('whole numbers: dets all zero?', np.all(np.abs(np.linalg.det(I)) < 1e-6))
# quarter turn flips sign
A = np.arange(1, 10).reshape(3, 3)**2.0; print('quarter turn: det', round(np.linalg.det(A)), '->', round(np.linalg.det(np.rot90(A))))
r = stats(P); print('real primes', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'dets'})
fs = [stats(fake()) for _ in range(20)]
for k in ['zero', 'pos', 'med_abs_norm', 'mean_norm', 'q90']:
    v = [f[k] for f in fs]; print(f'  {k:13s} real {r[k]:.4f}  fakes {np.mean(v):.4f} (min {min(v):.4f}, max {max(v):.4f})')
print('first real dets', r['dets'][:12])
# what zero-det prime faces look like
F = faces(P); d = np.round(np.linalg.det(F)); zi = np.nonzero(d == 0)[0][:5]
for i in zi: print('det 0 face:', F[i].astype(int).tolist())
json.dump(dict(real=r, fakes=fs), open('cube.json', 'w'))
