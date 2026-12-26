"""Fresh, out-of-sample test of the 1.2-1.4 x sqrt(window) lock guess (Jason Viera Sr. & Claude, 26 Dec 2026).
Predictor frozen from OLD data only (experiments/sqrtrule.json): digits of zeta's first zero for a complete run 2..top at window l2
  digits = A + B * top^2 / (l2 * ln l2)      (model E; leave-one-out on old data: mean error 2.2 digits, worst 9.8)
Threshold rule: lock (>= 6 digits, error < 1e-6) if top >= 1.4 sqrt(l2); no lock if top < 1.2 sqrt(l2); undecided in between.
Usage: python3 experiments/sqrtrule2.py plan | run"""
import json, math, os, sys, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor
WINDOWS = [15, 32, 44, 60, 85, 110, 140, 200]
def primes(n): return [p for p in range(2, n+1) if all(p % d for d in range(2, int(p**.5)+1))]
def fit():
    R = json.load(open('experiments/sqrtrule.json'))['rows']; X = []
    for r in R:
        ps = r['primes']
        if ps and ps == primes(max(ps)) and r['err'] > 1e-90 and max(ps) < r['l2']*0.5 and max(ps) >= 3:
            X.append((r['l2'], max(ps), r['digits']))
    l2, t, d = np.array(X).T
    A = np.array([np.ones_like(l2), t**2/l2/np.log(l2)]).T
    return np.linalg.lstsq(A, d, rcond=None)[0]
COEF = fit()
def pred_digits(l2, top): return float(COEF[0] + COEF[1]*top**2/l2/math.log(l2))
def threshold(l2, top):
    s = math.sqrt(l2)
    return 'LOCK' if top >= 1.4*s else ('no' if top < 1.2*s else 'undecided')
def cases(l2):
    s = math.sqrt(l2); P = primes(1000)
    below = max(p for p in P if p < 1.2*s)
    inside = [p for p in P if 1.2*s <= p < 1.4*s]
    above = min(p for p in P if p >= 1.4*s)
    return [below] + inside + [above]
def job(a):
    l2, top = a; N = int(2*l2 + 40); ps = primes(top); keep = ','.join(map(str, ps))
    env = dict(os.environ); env['KEEP'] = keep; suf = '_K' + keep.replace(',', '-')
    f = f'facets/aclg/hp_{l2}_N{N}{suf}.json'
    if not os.path.exists(f) or 'hp_err' not in json.load(open(f)):
        subprocess.run(['python3', 'hpN.py', str(l2), '400', str(N)], cwd='facets/aclg', env=env, capture_output=True)
    d = json.load(open(f)); return float(d['hp_err'][0])
if __name__ == '__main__':
    if sys.argv[1] == 'plan':
        print(f'frozen model: digits = {COEF[0]:.3f} + {COEF[1]:.3f} * top^2/(l2 ln l2)')
        for l2 in WINDOWS:
            for top in cases(l2):
                print(f'l2={l2:3d} sqrt={math.sqrt(l2):5.2f} band [{1.2*math.sqrt(l2):5.2f},{1.4*math.sqrt(l2):5.2f}) run 2..{top:2d}: '
                      f'threshold {threshold(l2, top):9s} predicted digits {pred_digits(l2, top):5.1f}')
    else:
        only = [int(a) for a in sys.argv[2:]] or WINDOWS
        todo = [(l2, top) for l2 in only for top in cases(l2)]; todo.sort(key=lambda a: -a[0])
        with ThreadPoolExecutor(2) as ex: errs = list(ex.map(job, todo))
        out = json.load(open('experiments/sqrtrule2.json')) if os.path.exists('experiments/sqrtrule2.json') else {}
        for (l2, top), e in zip(todo, errs):
            dg = -math.log10(max(e, 1e-300))
            out[f'{l2}_{top}'] = dict(l2=l2, top=top, err=e, digits=dg, pred_digits=pred_digits(l2, top), threshold=threshold(l2, top))
            print(l2, top, f'{dg:.1f} digits (pred {pred_digits(l2, top):.1f}, threshold {threshold(l2, top)})', flush=True)
        json.dump(out, open('experiments/sqrtrule2.json', 'w'), indent=1)
