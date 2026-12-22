import numpy as np, json, time, sys
src = open('stepanov.py').read().split("if __name__")[0]; exec(src)
def rank_mod(A, p):
    A = A.copy() % p; n_r, n_c = A.shape; r = 0
    for c in range(n_c):
        if r == n_r: break
        nz = np.nonzero(A[r:, c])[0]
        if not len(nz): continue
        k = r + nz[0]; A[[r, k]] = A[[k, r]]; A[r] = A[r]*inv(A[r, c], p) % p
        below = r + 1 + np.nonzero(A[r+1:, c])[0]
        if len(below): A[below] = (A[below] - np.outer(A[below, c], A[r])) % p
        r += 1
    return r
def system(p, J, K, m):                         # the same condition matrix as stepanov.run, without solving
    c = (p - 1)//2; G = [np.array([1], np.int64)]; fp = pder(np.array(F, np.int64), p)
    for i in range(m): G.append(padd(pmul(fp, G[i], p)*((c - i) % p) % p, pmul(F, pder(G[i], p), p), p))
    facts = [1]
    for i in range(1, m + 1): facts.append(facts[-1]*i % p)
    Gi = [G[i]*inv(facts[i], p) % p for i in range(m + 1)]; rows = []
    for e in range(m):
        cols = []
        for j in range(J):
            for t in range(K):
                mono = np.zeros(t + 1, np.int64); mono[t] = 1
                cols.append(np.concatenate([np.zeros(j, np.int64), pmul(ppow(F, e, p), hasse(mono, e, p), p)]))
            for t in range(K):
                mono = np.zeros(t + 1, np.int64); mono[t] = 1; acc = np.zeros(1, np.int64)
                for i in range(e + 1): acc = padd(acc, pmul(pmul(ppow(F, e - i, p), hasse(mono, e - i, p), p), Gi[i], p), p)
                cols.append(np.concatenate([np.zeros(j, np.int64), acc]))
        L = max(len(cc) for cc in cols); M = np.zeros((L, 2*J*K), np.int64)
        for k, cc in enumerate(cols): M[:len(cc), k] = cc
        rows.append(M)
    return np.vstack(rows)
out = []
for p in (101, 199):
    c = (p - 1)//2; Sd = [a for a in range(p) if peval(F, a, p) != 0 and pow(peval(F, a, p), c, p) == 1]
    roots = sum(peval(F, a, p) == 0 for a in range(p)); hasseS = (p + 1 + 2*p**.5 - 1 - roots)/2
    best = {'count': (1e9, None), 'rank': (1e9, None)}
    Js = range(2, 6) if p == 101 else range(3, 6)
    for J in Js:
        for K in range(c//2, p//2 + 1, max(1, p//20)):
            if 2*J*K > 1400: continue
            for m in range(3, 16):
                A = system(p, J, K, m); nunk = A.shape[1]; neq = A.shape[0]
                if K > p: continue
                rk = rank_mod(A, p)
                if rk >= nunk: break                  # no R at this m (rank jaw); larger m only adds conditions
                degcap = (J - 1)*p + K - 1 + 3*c       # deg R bound used by Stepanov
                b = degcap/m
                if nunk > neq and b < best['count'][0]: best['count'] = (b, (J, K, m, nunk, neq, rk))
                if b < best['rank'][0]: best['rank'] = (b, (J, K, m, nunk, neq, rk))
    # confirm the rank-best one by actually building R and checking it vanishes to order m on S
    J, K, m = best['rank'][1][:3]; r = run(p, J, K, m, verbose=False)
    rec = dict(p=p, S_true=len(Sd), S_hasse=hasseS, trivial=p - roots, count_best=best['count'], rank_best=best['rank'],
               rank_run=dict(degR=r['degR'], bound=r['bound'], verified=r['verified']) if r and 'degR' in r else None)
    out.append(rec)
    print(f"p {p}: true |S| {len(Sd)}, Hasse {hasseS:.1f} | count jaw best <= {best['count'][0]:.1f} {best['count'][1]} | rank jaw best <= {best['rank'][0]:.1f} {best['rank'][1]} | rank-best R: {rec['rank_run']}", flush=True)
json.dump(out, open('rankjaw.json', 'w'), indent=1, default=str)
