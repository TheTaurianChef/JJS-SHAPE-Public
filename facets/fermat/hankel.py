import mpmath as mp, json
mp.mp.dps = 80
Z = [mp.zetazero(n).imag for n in range(1, 301)]
def run(sigma, Nmax=14):
    def moments(pts, K):
        return [mp.re(mp.fsum(wt*mp.exp(-(x/sigma)**2)*x**k for x, wt in pts)) for k in range(K)]
    base = [(z/9, 1) for z in Z] + [(-z/9, 1) for z in Z]
    def planted(d):
        g = Z[0]/9; dd = d/9
        pts = [(z/9, 1) for z in Z[1:]] + [(-z/9, 1) for z in Z[1:]]
        for sgn in (1, -1): pts += [(sgn*(g - 1j*dd), mp.mpf(1)/2), (sgn*(g + 1j*dd), mp.mpf(1)/2)]
        return pts
    def minors(pts, N):
        m = moments(pts, 2*N - 1)
        return [mp.det(mp.matrix([[m[i + j] for j in range(n)] for i in range(n)])) for n in range(1, N + 1)]
    out = []
    for N in range(2, Nmax + 1):
        mt = minors(base, N); ok = all(v > 0 for v in mt)
        f = lambda d: min(minors(planted(d), N)) < 0
        if not f(mp.mpf('0.5')): out.append((N, ok, None)); print(f"sigma {sigma} N {N:2d}: true zeros all minors >0: {ok} | planted zero not caught for delta <= 0.5", flush=True); continue
        lo, hi = mp.mpf('1e-6'), mp.mpf('0.5')
        for _ in range(30):
            mid = (lo + hi)/2
            if f(mid): hi = mid
            else: lo = mid
        out.append((N, ok, float(hi)))
        print(f"sigma {sigma} N {N:2d}: true zeros all minors >0: {ok} | a minor turns negative once the zero is {float(hi):.4f} off the line", flush=True)
    return out
res = {}
for sigma in (2, 4):
    res[sigma] = run(sigma)
json.dump({str(k): v for k, v in res.items()}, open('hankel.json', 'w'), indent=1)
