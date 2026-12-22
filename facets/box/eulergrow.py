import numpy as np, itertools, math, json
from sympy import primerange
from sympy.combinatorics import Permutation
def make(n):
    tag = n
    ps = list(primerange(2, 200))[:n*n] if n != 'J' else None
    if n == 2: ps = [2, 7, 5, 3]
    if n == 'J': n = 3; ps = [2, 7, 11, 5, 3, 13, 23, 29, 31]
    P = np.array(ps, float).reshape(n, n)
    perms = [(Permutation(list(s)).signature(), s) for s in itertools.permutations(range(n))]
    def N(s):                                   # det(E) * prod(1 - p^-s), E = 1/(1 - p^-s): sum_sigma sgn prod_{off sigma}(1 - p^-s)
        s = np.asarray(s, complex); F = 1 - P[None]**(-s[..., None, None]) if s.ndim else 1 - P**(-s)
        tot = 0
        for sg, perm in perms:
            mask = np.ones((n, n), bool); mask[range(n), list(perm)] = False
            tot = tot + sg*np.prod(F[..., mask], axis=-1)
        return tot
    return ps, N, n
out = {}
for tag in (2, 'J', 3, 4, 5):
    ps, N, n = make(tag)
    roots = []
    for t0 in np.arange(0.3, 60, 0.3):
        for s0 in np.arange(-2.0, 2.01, 0.5):
            z = complex(s0, t0)
            for _ in range(60):
                h = 1e-7; f = N(np.array(z)); d = (N(np.array(z + h)) - f)/h
                if d == 0: break
                z2 = z - f/d
                if abs(z2 - z) < 1e-12: z = z2; break
                z = z2
            if 0.05 < z.imag < 60 and abs(N(np.array(z)))/abs(2.0**(-z)) < 1e-10 and abs(z2 - z) < 1e-9 and all(abs(z - q) > 1e-6 for q in roots): roots.append(z)
    re = np.array([r.real for r in roots])
    out[str(tag)] = dict(primes=len(ps), zeros=len(roots), re_min=float(re.min()), re_max=float(re.max()), mean_dist=float(np.mean(abs(re - 0.5))), within01=float(np.mean(abs(re - 0.5) < 0.1)), median_re=float(np.median(re)))
    o = out[str(tag)]
    print(f"{'Jason 3x3' if tag == 'J' else f'{n}x{n}'} ({o['primes']} primes, up to {ps[-1]}): {o['zeros']} zeros | real parts {o['re_min']:.2f} to {o['re_max']:.2f}, median {o['median_re']:.2f} | mean distance from 1/2: {o['mean_dist']:.3f} | within 0.1 of 1/2: {100*o['within01']:.1f}%", flush=True)
json.dump(out, open('eulergrow.json', 'w'), indent=1)
