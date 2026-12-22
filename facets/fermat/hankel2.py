import mpmath as mp, json
mp.mp.dps = 250
Z = [mp.zetazero(n).imag for n in range(1, 61)]
def moments(pts, K, sigma): return [mp.re(mp.fsum(wt*mp.exp(-(x/sigma)**2)*x**k for x, wt in pts)) for k in range(K)]
def pts_for(d):
    g = Z[0]/9; dd = mp.mpf(d)/9; pts = [(z/9, 1) for z in Z[1:]] + [(-z/9, 1) for z in Z[1:]]
    if d == 0: return pts + [(g, 1), (-g, 1)]
    for sgn in (1, -1): pts += [(sgn*(g - 1j*dd), mp.mpf(1)/2), (sgn*(g + 1j*dd), mp.mpf(1)/2)]
    return pts
def minmin(pts, N, sigma):
    m = moments(pts, 2*N - 1, sigma); H = mp.matrix([[m[i + j] for j in range(N)] for i in range(N)])
    # smallest leading-minor ratio sign via Cholesky attempt
    try: mp.cholesky(H); return 1
    except Exception: return -1
res = {}
for sigma in (1.0, 1.5):
    rows = []
    for N in (10, 15, 20, 25, 30):
        okt = minmin(pts_for(0), N, sigma) > 0
        caught = None
        for d in ('0.5', '0.3', '0.2', '0.1', '0.05'):
            if minmin(pts_for(d), N, sigma) < 0: caught = d
            else: break
        rows.append((N, okt, caught)); print(f"sigma {sigma} N {N}: true zeros positive: {okt} | planted zero caught down to delta = {caught}", flush=True)
    res[sigma] = rows
json.dump({str(k): v for k, v in res.items()}, open('hankel2.json', 'w'), indent=1)
