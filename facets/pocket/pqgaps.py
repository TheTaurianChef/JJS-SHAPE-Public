import numpy as np, json
L = 10**4; N = L*L + 5000
s = np.ones(N, bool); s[:2] = False
for i in range(2, int(N**.5)+1):
    if s[i]: s[i*i::i] = False
PR = np.flatnonzero(s)
P = PR[(PR >= 3) & (PR < L)]
I, J = np.triu_indices(len(P), 1); p, q = P[I], P[J]; n = p*q; keep = n > 10**6; p, q, n = p[keep], q[keep], n[keep]
rng = np.random.default_rng(2)
def gap(x): return PR[np.searchsorted(PR, x, side="right")] - x
def foot(x):
    k = np.zeros(x.shape, int); v = x + 1
    while True:
        e = v % 2 == 0
        if not e.any(): return k
        v[e] //= 2; k[e] += 1
out = {"pairs": int(len(n))}
g = gap(n); ln = np.log(n.astype(float))
A = n + 2*rng.integers(-500, 500, len(n)); gA = gap(A)
B = n + 30030*rng.integers(-30, 31, len(n)); B = np.minimum(B, N-6000-30030); gB = gap(B)
C = PR[np.searchsorted(PR, n) + rng.integers(-50, 50, len(n))]; gC = gap(C)
for nm, gg, xx in [("pq", g, n), ("A_odd_same_size", gA, A), ("B_same_wheel_spoke", gB, B), ("C_random_nearby_prime", gC, C)]:
    l = np.log(xx.astype(float))
    out[nm] = dict(mean_gap_over_log=float((gg/l).mean()), share_gap2=float((gg == 2).mean()),
                   share_gap_le6=float((gg <= 6).mean()), max_gap=int(gg.max()))
k = foot(n.copy())
out["pq_mean_gap_over_log_by_foot"] = {int(j): round(float((g[k == j]/ln[k == j]).mean()), 4) for j in (1, 2, 3, 4)}
kB = foot(B.copy()); lB = np.log(B.astype(float))
out["B_mean_gap_over_log_by_foot"] = {int(j): round(float((gB[kB == j]/lB[kB == j]).mean()), 4) for j in (1, 2, 3, 4)}
se = (g/ln).std()/np.sqrt(len(n)); out["z_pq_vs_B"] = float(((g/ln).mean()-(gB/np.log(B.astype(float))).mean())/(se*np.sqrt(2)))
lC=np.log(C.astype(float)); out["z_pq_vs_C"]=float(((g/ln).mean()-(gC/lC).mean())/(se*np.sqrt(2)))
print(json.dumps(out, indent=1)); json.dump(out, open("experiments/pqgaps.json", "w"), indent=1)
