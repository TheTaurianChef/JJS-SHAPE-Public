# Jason's trigger: turn when the face's polynomial finds a zero. Polynomial = the face's characteristic polynomial
# x^3 - tr x^2 + c2 x - det. "Finds a zero" = has a whole-number root (det = 0 is the root x = 0).
import numpy as np, json
exec(open('cube.py').read().split('# whole numbers')[0])
def charpoly(a):
    a = [[int(v) for v in r] for r in a]
    tr = a[0][0]+a[1][1]+a[2][2]
    c2 = sum(a[i][i]*a[j][j]-a[i][j]*a[j][i] for i, j in [(0,1),(0,2),(1,2)])
    d = (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1]) - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
         + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))
    return tr, c2, d
def int_roots(a):
    tr, c2, d = charpoly(a); out = []
    for ev in np.linalg.eigvals(np.array(a, float)):
        if abs(ev.imag) < 1e-6:
            k = int(round(ev.real))
            if k**3 - tr*k**2 + c2*k - d == 0: out.append(k)
    return sorted(set(out))
def run(pr):
    Fs = faces(pr); hits = [(i, int_roots(f)) for i, f in enumerate(Fs)]
    hits = [(i, r) for i, r in hits if r]
    return len(Fs), hits
n, h = run(P)
print('real: faces', n, 'with a whole-number root', len(h), f'({len(h)/n:.3%})')
from collections import Counter
print('  roots seen:', Counter(r for _, rs in h for r in rs).most_common(8))
for i, r in h[:6]: print('  face', faces(P)[i].astype(int).ravel()[[0, -1]].tolist(), 'roots', r)
fr = []
for _ in range(10):
    m, hh = run(fake()); fr.append(len(hh)/m)
print('fakes:', [f'{v:.3%}' for v in fr])
json.dump(dict(real=len(h)/n, real_count=len(h), faces=n, fakes=fr, examples=[(faces(P)[i].astype(int).tolist(), r) for i, r in h[:10]]), open('roots.json', 'w'))
