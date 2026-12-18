"""Lemma E at 3x3x3, split at site 1 (3 -> 2), sampled (2026-12-18). Equal weights.
Exact/support-only arguments: R (an X2 or X3 value unused -> shape fits 3x3x2, certified), A2 (label unused), A5 (two labels with the
same single-cell slice), A1T (TRANSVERSAL: three cells pairwise differing in every coordinate; uniform P gives every cut log2 3, which
meets the cut-wise caps of the 2x3x3 shrunk tensor (1, log2 3, log2 3): any weights).
For the rest: numerical Hc(T) vs min_j Hc(Umax(j)), and the Q-certificate UB for Umax."""
import itertools, json, numpy as np, time, sys
exec(open("lemmaE_push.py").read().split("st = {")[0]); exec(open("cert_ub.py").read().split("# Two-sided")[0])
cells = list(itertools.product(range(3), range(3), range(3)))
def umax(S, j):
    T = set(S); a, b = [x for x in range(3) if x != j]; R = list(itertools.product(range(3), range(3)))
    return [(0,) + r for r in R if (a,) + r in T or (j,) + r in T] + [(1,) + r for r in R if (b,) + r in T or (j,) + r in T]
seed, N = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng(seed)
st = dict(R=0, A2=0, A5=0, A1T=0, num_ok=0, num_fail=0, cert_ok=0, cert_miss=0); fails = []; misses = []; t0 = time.time()
for t in range(N):
    dens = rng.uniform(0.08, 0.5); S = [c for c in cells if rng.random() < dens]
    if not S: continue
    if len({c[1] for c in S}) < 3 or len({c[2] for c in S}) < 3: st["R"] += 1; continue
    if len({c[0] for c in S}) < 3: st["A2"] += 1; continue
    sl = [frozenset(c[1:] for c in S if c[0] == x) for x in range(3)]
    if any(len(sl[a]) == 1 and sl[a] == sl[b] for a, b in itertools.combinations(range(3), 2)): st["A5"] += 1; continue
    if any(all(len({c[v] for c in tr}) == 3 for v in range(3)) for tr in itertools.combinations(S, 3)): st["A1T"] += 1; continue
    hT, P = Hc(S); LB = value(S, P); hs = [Hc(umax(S, j))[0] for j in range(3)]; j = int(np.argmin(hs))
    if hs[j] <= hT + 1e-6: st["num_ok"] += 1
    else: st["num_fail"] += 1; fails.append(dict(S=S, hT=hT, hs=hs))
    u = min(ub(umax(S, jj), (2, 3, 3), [0.5] * 3, restarts=3)[0] for jj in range(3))
    if u < LB - 1e-9: st["cert_ok"] += 1
    else: st["cert_miss"] += 1; misses.append(dict(S=S, LB=LB, UB=u, hUmin=hs[j]))
print(seed, st, round(time.time() - t0), "s", flush=True)
json.dump(dict(stat=st, fails=fails, misses=misses), open(f"lemmaE_333_sample_{seed}.json", "w"))
