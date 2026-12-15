"""The detectors chained into one workflow, called on demand (2026-12-15, Jason Viera Sr.: "Chain the detectors as a
workflow and then call it when we need a zero").
zero_near(t) -> nearest confirmed zero. If t's segment (length 5) is not yet in the shared LEDGER, it runs the workflow:
  1. facet on the line, primes <= 1e4: candidate dips (matrix rows: depth, width, wave).
  2. backward-from-infinity check (sigma = 1.05, same primes): a candidate with a backward dip within 0.3 is 'agreed'.
  3. learned failure rule (deep x wide, threshold from feature_flag.py's run-1 record): re-check with primes <= 1e5.
  4. ledger: cumulative count vs theta(t)/pi + 1 (Turing-style), carried between calls.
  5. final outside check: sign change of Hardy's Z (mpmath siegelz) across each candidate; a flagged or unconfirmed spot
     gets a small Z scan (+-0.6, step 0.1) to recover both zeros of a merged pair. Z evaluations are counted.
New failures (by the Z check alone, no answer key) are appended to the failure record.
Test on fresh heights 1300-1500: a full sweep, then 20 random zero_near calls.  Usage: python3 workflow.py"""
import json, numpy as np, mpmath as mp
exec(open('wave_chain.py').read().split('chunk = dict')[0])
mp.mp.dps = 15
THR = json.load(open('feature_flag.json'))['threshold']
LEDGER = dict(zeros={}, done=set(), count=None, failures=[], cost_primes=0, z_evals=0)
def Zf(x): LEDGER['z_evals'] += 1; return float(mp.siegelz(x))
def backward_dips(a, b, X=10**4, sg=1.05):
    ln, L = lam(X); t = np.arange(a-1, b+1, 0.02); S = np.cos(np.outer(t, ln)) @ (L*np.exp(-sg*ln))
    return t[1:-1][(S[1:-1] < S[:-2]) & (S[1:-1] < S[2:])]
def zscan(lo, hi, step=0.1):
    xs = np.arange(lo, hi + 1e-9, step); v = [Zf(x) for x in xs]; out = []
    for i in range(len(xs) - 1):
        if v[i] == 0 or v[i]*v[i+1] < 0:
            out.append(float(mp.findroot(lambda s: mp.siegelz(s), (xs[i], xs[i+1]), solver='anderson')))
            LEDGER['z_evals'] += 8
    return out
def workflow(a):
    b = a + SEG; M = matrix(a, b); LEDGER['cost_primes'] += len(lam(10**4)[0])*SEG*2          # facet + backward
    bd = backward_dips(a, b); confirmed = []
    for r in M:
        x = r['x']; flagged = r['feat'][0]*r['feat'][1] >= THR
        agreed = len(bd) and np.min(np.abs(bd - x)) < 0.3
        if flagged:
            LEDGER['cost_primes'] += len(lam(10**5)[0])*2
            pts = refine(x) or [x]
        else:
            pts = [x]
        for p in pts:
            if Zf(p - 0.12)*Zf(p + 0.12) < 0 and agreed is not False:
                confirmed.append(float(mp.findroot(lambda s: mp.siegelz(s), p))); LEDGER['z_evals'] += 6
            else:
                got = zscan(p - 0.6, p + 0.6)
                if not got: LEDGER['failures'].append(dict(x=float(p), feat=r['feat'], kind='no sign change'))
                elif len(got) > 1: LEDGER['failures'].append(dict(x=float(p), feat=r['feat'], kind=f'{len(got)} zeros under one dip'))
                confirmed += got
    for z in confirmed:
        if a <= z < b: LEDGER['zeros'][round(z, 6)] = z
    LEDGER['done'].add(a)
    if LEDGER['count'] is None: LEDGER['count'] = int((Z < a).sum())                        # known count below start
    LEDGER['count'] += sum(1 for z in LEDGER['zeros'] if a <= z < b)
    gap = LEDGER['count'] - float(mp.siegeltheta(b)/mp.pi + 1)
    if abs(gap) > 1.5:                                                                        # tally says something missing
        for z in zscan(a, b, 0.1):
            LEDGER['zeros'][round(z, 6)] = z
def zero_near(t):
    a = int(t // SEG * SEG)
    for s in (a - SEG, a, a + SEG):
        if s not in LEDGER['done']: workflow(s)
    zs = np.array(sorted(LEDGER['zeros'].values())); return float(zs[np.argmin(np.abs(zs - t))])
# full sweep 1300-1500
for a in range(1300, 1500, SEG): workflow(a)
zs = Z[(Z > 1300) & (Z < 1500)]; fa = np.array(sorted(z for z in LEDGER['zeros'].values() if 1300 < z < 1500))
rec = float(np.mean([np.min(np.abs(fa - g)) < .01 for g in zs])); pre = float(np.mean([np.min(np.abs(zs - e)) < .01 for e in fa]))
err = float(np.median([np.min(np.abs(zs - e)) for e in fa]))
print(f"workflow sweep 1300-1500: {len(zs)} true zeros, {len(fa)} returned; recall {rec:.3f}, precision {pre:.3f} (within 0.01),"
      f" median error {err:.1e}; prime cost {LEDGER['cost_primes']:.2e}, Hardy Z evaluations {LEDGER['z_evals']}")
print(f"failures recorded by the Z check: {len(LEDGER['failures'])}: " + ", ".join(sorted(set(f['kind'] for f in LEDGER['failures']))))
# plain Z scan for comparison (no primes at all)
LEDGER['z_evals'] = 0; plain = zscan(1300, 1500, 0.1); zev = LEDGER['z_evals']
fp = np.array(plain); recp = float(np.mean([np.min(np.abs(fp - g)) < .01 for g in zs]))
print(f"plain Hardy Z scan, step 0.1 (no primes): recall {recp:.3f}, Z evaluations {zev}")
rng = np.random.default_rng(3); calls = []
for t in rng.uniform(1300, 1500, 20):
    z = zero_near(t); truth = float(zs[np.argmin(np.abs(zs - t))]); calls.append(dict(t=float(t), got=z, true=truth, ok=abs(z - truth) < .01))
print(f"zero_near calls: {sum(c['ok'] for c in calls)}/20 returned the true nearest zero")
json.dump(dict(recall=rec, precision=pre, median_error=err, prime_cost=LEDGER['cost_primes'], failures=LEDGER['failures'],
               plain_z_recall=recp, plain_z_evals=zev, calls=calls), open('workflow.json', 'w'), indent=1)
