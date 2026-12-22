import numpy as np, json
# Franel's identity: sum_v (F_v - v/N)^2 = (1/(12N)) sum_{a,b<=Q} M(Q/a) M(Q/b) gcd(a,b)^2/(ab),  N = sum phi
def mobius(n):
    mu = np.ones(n+1, int); mu[0] = 0; isp = np.ones(n+1, bool); isp[:2] = False
    for p in range(2, n+1):
        if isp[p]:
            isp[2*p::p] = False; mu[p::p] *= -1; mu[p*p::p*p] = 0
    return mu
rows = {l.split()[0]: l.split() for l in open('farey.txt')}
out = {}
for Q in (125, 250, 500, 1000, 2000):
    mu = mobius(Q); M = np.cumsum(mu); a = np.arange(1, Q+1); Ma = M[Q//a]
    g = np.gcd.outer(a, a).astype(float)
    rhs = (Ma[:, None]*Ma[None, :]*g**2/np.outer(a, a)).sum()
    N = int(rows[str(Q)][1]) - 1; lhs = float(rows[str(Q)][5])
    out[Q] = dict(direct=lhs, franel=rhs/(12*N), Q_times_D2=Q*lhs, maxM=int(abs(M).max()), maxM_over_sqrtQ=float(abs(M).max()/np.sqrt(Q)))
    print(f"Q {Q}: direct {lhs:.6e} | Franel via Mertens {rhs/(12*N):.6e} | Q*D2 {Q*lhs:.3f} | max|M|/sqrt(Q) {abs(M).max()/np.sqrt(Q):.3f}")
D1 = [(int(k), float(v[4])) for k, v in rows.items()]
x = np.log([q for q, _ in D1]); y = np.log([s for _, s in D1]); print('D1 exponent', np.polyfit(x, y, 1)[0])
D2 = [(int(k), float(v[5])) for k, v in rows.items()]; print('D2 exponent', np.polyfit(x, np.log([s for _, s in D2]), 1)[0])
json.dump(out, open('franel.json', 'w'), indent=1)
