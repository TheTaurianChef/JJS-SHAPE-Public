"""Square-root lock rule test (Jason Viera Sr. & Claude, 26 Dec 2026).
Rule: at window l2 the first zero LOCKS (error < 1e-6, as pre-registered in the seven test) iff the kept primes contain the
unbroken run 2,3,5,... up to q = first prime > sqrt(l2). Gaps fatal, extra larger primes harmless.
Usage: python3 experiments/sqrtrule.py plan | run"""
import subprocess, json, os, sys, math
from concurrent.futures import ThreadPoolExecutor
WINDOWS = [8, 10, 17, 24, 26, 37, 48, 50, 70, 97, 120, 122, 168, 170]
def primes(n): return [p for p in range(2, n+1) if all(p % d for d in range(2, int(p**.5)+1))]
def run_to(q): return [p for p in primes(q)]
def cases(l2):
    P = primes(l2); q = next(p for p in primes(1000) if p > math.sqrt(l2)); i = P.index(q)
    R = run_to(q); out = []
    out.append(('run to q', R, True))
    out.append(('run to prime below q', R[:-1], False))
    rm = 3 if q >= 5 else 2
    out.append((f'run to q minus {rm}', [p for p in R if p != rm], False))
    far = [p for p in P if p > q]
    if len(far) >= 2: out.append((f'run to q plus far {far[-1]}', R + [far[-1]], True))
    if far: out.append((f'run to next prime {far[0]} (bonus digits)', R + [far[0]], True))
    out.append(('all primes (control)', P, True))
    return q, out
def key(ps, l2): return None if ps == primes(l2) else ','.join(map(str, ps))
def job(a):
    l2, ps = a; N = int(2*l2 + 40); keep = key(ps, l2)
    env = dict(os.environ); suf = ''
    if keep is not None: env['KEEP'] = keep; suf = '_K' + (keep.replace(',', '-') or 'none')
    f = f'facets/aclg/hp_{l2}_N{N}{suf}.json'
    if not os.path.exists(f) or 'hp_err' not in json.load(open(f)):
        subprocess.run(['python3', 'hpN.py', str(l2), '400', str(N)], cwd='facets/aclg', env=env, capture_output=True)
    d = json.load(open(f)); return float(d['hp_err'][0]), float(d['lam'])
if sys.argv[1] == 'plan':
    for l2 in WINDOWS:
        q, cs = cases(l2); print(f'l2={l2:3d} sqrt={math.sqrt(l2):5.2f} q={q:2d}: ' +
              ' | '.join(f"{n} {{{','.join(map(str, ps))}}} -> {'LOCK' if lk else 'no'}" for n, ps, lk in cs))
else:
    todo = [(l2, ps) for l2 in WINDOWS for _, ps, _ in cases(l2)[1]]
    todo = list(dict.fromkeys((l2, tuple(ps)) for l2, ps in todo)); todo.sort(key=lambda a: -a[0])
    with ThreadPoolExecutor(2) as ex: R = dict(zip(todo, ex.map(lambda a: job((a[0], list(a[1]))), todo)))
    res = []; held = 0; tot = 0
    for l2 in WINDOWS:
        q, cs = cases(l2); ctrl = R[(l2, tuple(cs[-1][1]))][0] < 1e-6
        for n, ps, lk in cs:
            e, lam = R[(l2, tuple(ps))]; obs = e < 1e-6
            scored = ctrl and 'control' not in n and 'bonus' not in n
            if scored: tot += 1; held += (obs == lk)
            res.append(dict(l2=l2, q=q, case=n, primes=ps, predicted=lk, err=e, digits=-math.log10(max(e, 1e-300)), locked=obs,
                            scored=scored, held=(obs == lk) if scored else None, lam=lam))
            print(f"l2={l2:3d} q={q:2d} {n:36s} err {e:8.1e} ({-math.log10(max(e,1e-300)):5.1f} dig) pred {'LOCK' if lk else 'no  '} obs {'LOCK' if obs else 'no  '}"
                  + ('' if not scored else ('  OK' if obs == lk else '  *** MISS')) + ('' if ctrl else '  [window untestable: control fails]'))
    print(f'predictions held: {held}/{tot}')
    json.dump(dict(rows=res, held=held, total=tot), open('experiments/sqrtrule.json', 'w'), indent=1)
