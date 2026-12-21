# Stepanov's method, run for real over F_p, for y^2 = f(x) = x^3 + x + 1.
import numpy as np, json, sys, time
F = [1, 1, 0, 1]                                         # f = 1 + x + x^3 (coefficients low -> high)
def pmul(a, b, p): return np.convolve(np.array(a, np.int64), np.array(b, np.int64)) % p if len(a) and len(b) else np.zeros(0, np.int64)
def pder(a, p): return (np.arange(1, len(a)) * np.array(a[1:], np.int64)) % p if len(a) > 1 else np.zeros(1, np.int64)
def padd(a, b, p):
    n = max(len(a), len(b)); r = np.zeros(n, np.int64); r[:len(a)] += a; r[:len(b)] += b; return r % p
def ppow(a, k, p):
    r = np.array([1], np.int64)
    for _ in range(k): r = pmul(r, a, p)
    return r
def peval(a, x, p):
    v = 0
    for c in a[::-1]: v = (v * x + int(c)) % p
    return v
def inv(a, p): return pow(int(a) % p, p - 2, p)
def hasse(a, e, p):                                       # e-th Hasse derivative (e < p): (1/e!) d^e/dx^e
    r = np.array(a, np.int64)
    for _ in range(e): r = pder(r, p)
    fact = 1
    for i in range(1, e + 1): fact = fact * i % p
    return r * inv(fact, p) % p
def solve_mod(A, p):                                      # one nonzero null vector of A mod p
    A = A.copy() % p; n_r, n_c = A.shape; piv = []; r = 0
    for c in range(n_c):
        if r == n_r: break
        nz = np.nonzero(A[r:, c])[0]
        if not len(nz): continue
        k = r + nz[0]; A[[r, k]] = A[[k, r]]
        A[r] = A[r] * inv(A[r, c], p) % p
        others = np.nonzero(A[:, c])[0]; others = others[others != r]
        if len(others): A[others] = (A[others] - np.outer(A[others, c], A[r])) % p
        piv.append(c); r += 1
    free = [c for c in range(n_c) if c not in set(piv)]
    if not free: return None
    v = np.zeros(n_c, np.int64); v[free[0]] = 1
    for i, c in enumerate(piv): v[c] = (-A[i, free[0]]) % p
    return v
def run(p, J, K, m, verbose=True):
    d = 3; c = (p - 1) // 2
    G = [np.array([1], np.int64)]                         # G_{i+1} = (c - i) f' G_i + f G_i'   (f^i d^i(f^c) = f^c G_i)
    fp = pder(np.array(F, np.int64), p)
    for i in range(m): G.append(padd(pmul(fp, G[i], p) * ((c - i) % p) % p, pmul(F, pder(G[i], p), p), p))
    facts = [1]
    for i in range(1, m + 1): facts.append(facts[-1] * i % p)
    Gi = [G[i] * inv(facts[i], p) % p for i in range(m + 1)]   # f^i D^i(f^c) = f^c * Gi[i]
    nunk = 2 * J * K
    rows = []
    for e in range(m):
        # T_e(x) = sum_j x^j [ f^e D^e r_j + sum_{i<=e} f^(e-i) D^(e-i) s_j * Gi[i] ]  must vanish identically
        cols = []
        for j in range(J):
            for t in range(K):                            # unknown r_{j,t}: coefficient of x^t in r_j
                mono = np.zeros(t + 1, np.int64); mono[t] = 1
                cols.append(np.concatenate([np.zeros(j, np.int64), pmul(ppow(F, e, p), hasse(mono, e, p), p)]))
            for t in range(K):                            # unknown s_{j,t}
                mono = np.zeros(t + 1, np.int64); mono[t] = 1; acc = np.zeros(1, np.int64)
                for i in range(e + 1):
                    acc = padd(acc, pmul(pmul(ppow(F, e - i, p), hasse(mono, e - i, p), p), Gi[i], p), p)
                cols.append(np.concatenate([np.zeros(j, np.int64), acc]))
        L = max(len(cc) for cc in cols); M = np.zeros((L, nunk), np.int64)
        for k, cc in enumerate(cols): M[:len(cc), k] = cc
        rows.append(M)
    A = np.vstack(rows); neq = A.shape[0]
    v = solve_mod(A, p)
    if v is None: return None
    # assemble R(x) = sum_j x^{jp} (r_j + s_j f^c)
    fc = ppow(F, c, p); R = np.zeros((J - 1) * p + K + 3 * c + 1, np.int64)
    for j in range(J):
        r = v[(2*j)*K:(2*j+1)*K]; s = v[(2*j+1)*K:(2*j+2)*K]
        blk = padd(r, pmul(s, fc, p), p); R[j*p:j*p + len(blk)] = (R[j*p:j*p + len(blk)] + blk) % p
    nzR = np.nonzero(R)[0]
    if not len(nzR): return dict(p=p, J=J, K=K, m=m, zero=True)
    degR = int(nzR[-1])
    S = [a for a in range(p) if peval(F, a, p) != 0 and pow(peval(F, a, p), c, p) == 1]
    ok = all(all(peval(hasse(R[:degR + 1], e, p), a, p) == 0 for e in range(m)) for a in S)
    roots = sum(peval(F, a, p) == 0 for a in range(p)); pts = 2 * len(S) + roots + 1
    out = dict(p=p, J=J, K=K, m=m, unknowns=nunk, conditions=int(neq), naive_conditions=m * len(S), degR=degR,
               S=len(S), bound=degR / m, verified=bool(ok), points=pts, hasse_hi=p + 1 + 2 * p**.5, S_hasse=(p + 1 + 2*p**.5 - 1 - roots)/2)
    if verbose: print(out, flush=True)
    return out
if __name__ == '__main__':
    res = []
    for p, J, K, m in [(101, 3, 44, 5), (101, 4, 46, 7), (199, 4, 94, 7), (199, 5, 94, 9), (307, 5, 150, 9), (307, 6, 150, 11)]:
        t = time.time(); r = run(p, J, K, m); print(f'   ({time.time() - t:.1f}s)'); res.append(r)
    json.dump(res, open('stepanov.json', 'w'), indent=1)
