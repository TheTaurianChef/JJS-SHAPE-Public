import numpy as np, json, math
L = 10**4; N = L * L + 2
spf = np.zeros(N, dtype=np.uint32)
for p in range(2, int(N**.5) + 1):
    if spf[p] == 0:
        s = spf[p*p::p]; s[s == 0] = p; spf[p*p::p] = s
idx = np.arange(N, dtype=np.uint32); m0 = spf == 0; spf[m0] = idx[m0]; del idx, m0
P = np.array([p for p in range(3, L) if spf[p] == p], dtype=np.int64)
I, J = np.triu_indices(len(P), 1); p, q = P[I], P[J]; n = p * q + 1
k = np.zeros(n.shape, np.int64); v = n.copy()
while True:
    e = (v % 2 == 0)
    if not e.any(): break
    v[e] //= 2; k[e] += 1
out = {"pairs": int(len(n))}
vals, cnt = np.unique(k, return_counts=True)
out["foot_share"] = {int(a): round(float(c / len(k)), 5) for a, c in zip(vals[:8], cnt[:8])}
out["foot_mean"] = float(k.mean())
for r in (4, 8):
    same = (p % r) == (q % r)
    out[f"foot1_when_p,q same mod {r}"] = float((k[same] == 1).mean())
ok = v > 1
isprime = spf[v[ok]] == v[ok]
out["odd_part_prime_share"] = float(isprime.mean())
# fair forecast: odd, coprime to p and q; Mertens-style density 2/log v * prod adj
vv = v[ok].astype(float); pp = p[ok].astype(float); qq = q[ok].astype(float)
f = (2 / np.log(vv)) * (pp / (pp - 1)) * (qq / (qq - 1))
out["forecast_prime_share"] = float(f.mean())
out["ratio_actual_to_forecast"] = float(isprime.mean() / f.mean())
# by foot
for kk in (1, 2, 3, 4):
    s = (k[ok] == kk)
    out[f"prime_ratio_foot{kk}"] = float(isprime[s].mean() / f[s].mean())
sm = spf[v[ok]].astype(np.int64)
vals, cnt = np.unique(sm, return_counts=True)
o = np.argsort(-cnt)[:10]
out["top_smallest_factors"] = [[int(vals[i]), int(cnt[i])] for i in o]
smallp = [r for r in range(3, 60) if spf[r] == r]
out["share_divisible_by"] = {r: round(float((v % r == 0).mean()), 4) for r in smallp[:8]}
out["expected_1_over_(r-1)"] = {r: round(1/(r-1), 4) for r in smallp[:8]}
print(json.dumps(out, indent=1)); json.dump(out, open("experiments/pqwheel.json", "w"), indent=1)
