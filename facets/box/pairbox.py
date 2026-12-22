import numpy as np, math, json
from sympy import isprime
T = 400.0
def pairs(c): return [(c - d, c + d) for d in range(1, c - 1) if isprime(c - d) and isprime(c + d)]
def stats(L):                                   # L: n x n array of log(q/p)
    def D(u):
        u = np.asarray(u, complex); E = 2*np.cosh(u[..., None, None]*L); return np.linalg.det(E)
    t = np.arange(1e-3, T, 2e-3); v = D(1j*t).real
    on = int(np.sum(np.sign(v[:-1]) != np.sign(v[1:])))
    a, b, n = -3.0, 3.0, 300000
    z = np.concatenate([a + 1e-3j + (b - a)*np.linspace(0, 1, n), b + 1j*(1e-3 + (T - 1e-3)*np.linspace(0, 1, n)),
                        b + 1j*T - (b - a)*np.linspace(0, 1, n), a + 1j*(T - (T - 1e-3)*np.linspace(0, 1, n))])
    ph = np.unwrap(np.angle(D(z))); tot = round((ph[-1] - ph[0])/(2*math.pi))
    return on, tot
out = {}
for size in (2, 3):
    rows = []
    for c in range(12, 601, 2):
        P = pairs(c)
        if len(P) < size*size: continue
        L = np.array([math.log(q/p) for p, q in P[:size*size]]).reshape(size, size)
        on, tot = stats(L)
        if tot > 0: rows.append((c, c % 3 == 0, on, tot))
    A = np.array([(r[2], r[3]) for r in rows if r[1]]); B = np.array([(r[2], r[3]) for r in rows if not r[1]])
    sa, sb = A[:, 0].sum()/A[:, 1].sum(), B[:, 0].sum()/B[:, 1].sum()
    ma, mb = np.mean(A[:, 0]/A[:, 1]), np.mean(B[:, 0]/B[:, 1])
    out[size] = dict(n3=len(A), nnot=len(B), share3=float(sa), sharenot=float(sb), mean3=float(ma), meannot=float(mb), rows=rows)
    print(f"{size}x{size} boxes: centres divisible by 3: {len(A)} boxes, {100*sa:.1f}% of zeros on the line (box average {100*ma:.1f}%) | "
          f"other centres: {len(B)} boxes, {100*sb:.1f}% (box average {100*mb:.1f}%)", flush=True)
    print("   e.g.", [(r[0], f"{r[2]}/{r[3]}") for r in rows[:8]])
json.dump({str(k): v for k, v in out.items()}, open('pairbox.json', 'w'), indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else bool(o))
