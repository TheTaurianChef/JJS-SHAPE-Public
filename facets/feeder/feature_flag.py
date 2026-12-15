"""Follow-up to wave_chain.py: the stored failure WAVES do not separate failures (flag hit rate 0.19 vs base 0.22), but the
stored failure FEATURES do: failures are DEEP and WIDE dips (two zeros merged into one dip). Learn the rule from run 1's
failure record (depth x width above the 30% quantile of run-1 failures... simple threshold), apply to runs 2 and 3.
Usage: python3 feature_flag.py"""
import json, numpy as np
exec(open('wave_chain.py').read().split('chunk = dict')[0])
R1 = [r for a in range(1000, 1100, SEG) for r in matrix(a, a+SEG)]
s1 = np.array([r['feat'][0]*r['feat'][1] for r in R1]); f1 = np.array([failed(r['x'], Z) for r in R1])
thr = float(np.quantile(s1[f1], 0.3))                      # learned from the stored failures of run 1
out = dict(threshold=thr)
for a0, a1 in ((1100, 1200), (1200, 1300)):
    found, cost, fl, hits = [], 0, 0, 0; nref = len(lam(10**5)[0])*2
    for a in range(a0, a1, SEG):
        M = matrix(a, a+SEG); cost += len(lam(10**4)[0])*SEG
        for r in M:
            if r['feat'][0]*r['feat'][1] >= thr:
                fl += 1; cost += nref; hits += int(failed(r['x'], Z)); found += refine(r['x'])
            else: found.append(r['x'])
    fa = np.array(sorted(set(round(v, 2) for v in found))); zs = Z[(Z > a0) & (Z < a1)]
    rec = float(np.mean([np.min(np.abs(fa - g)) < .2 for g in zs])); pre = float(np.mean([np.min(np.abs(zs - e)) < .2 for e in fa]))
    out[f'{a0}-{a1}'] = dict(recall=rec, precision=pre, cost=cost, flagged=fl, hit_rate=hits/max(fl, 1))
    print(f"{a0}-{a1}: recall {rec:.2f}, precision {pre:.2f}, cost {cost:.2e}, flagged {fl}, of which real failures {hits/max(fl,1):.2f}")
json.dump(out, open('feature_flag.json', 'w'), indent=1)
