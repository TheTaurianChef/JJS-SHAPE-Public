"""Self-calling zero finder with a SHARED variable (2026-12-15, Jason Viera Sr.: "create a shared variable that exists inside
the function and outside of it so that its value is always available every time it gets updated").
LEDGER is one object, visible inside every call and outside: the zeros found so far and the running tally against the
smooth count N(t) = theta(t)/pi + 1. Each call reads it before deciding and updates it after. Instead of checking each
segment alone (adaptive.py, fooled when a zero slips across a boundary), a call checks the CUMULATIVE tally: is the number
of zeros found up to b within 1 of N(b)? A zero that slipped into the next segment is then carried, not chased.
"More or less": too few or too many both trigger a self-call with 10x more primes.  Usage: python3 shared_state.py"""
import json, numpy as np, mpmath as mp
exec(open('adaptive.py').read().split('def expected')[0].split('"""', 2)[2])   # reuse lam, dips, data
def Nsmooth(t): return float(mp.siegeltheta(t)/mp.pi + 1)
LEDGER = dict(found=[], count=int((Z < T0).sum()), calls=[])          # the shared variable (start: zeros below 1000 known)
def finder(a, b, X):
    d = dips(a, b, X); LEDGER['calls'].append((a, b, X, len(lam(X)[0])))
    off = LEDGER['count'] + len(d) - Nsmooth(b)                        # read the shared tally
    if abs(off) <= 1 or X >= 10**6:
        LEDGER['found'] += list(d); LEDGER['count'] += len(d)         # update it
        return
    finder(a, b, X*10)                                                 # call itself for more
for a in range(T0, T1, SEG): finder(a, a+SEG, 10**3)
found = np.array(LEDGER['found'])
rec = float(np.mean([np.min(np.abs(found - g)) < .2 for g in z])); pre = float(np.mean([np.min(np.abs(z - e)) < .2 for e in found]))
cost = sum(n*(b-a) for a, b, X, n in LEDGER['calls'])
lv = {X: sum(1 for c in LEDGER['calls'] if c[2] == X) for X in (10**3, 10**4, 10**5, 10**6)}
print(f"shared-ledger self-calling: recall {rec:.2f}, precision {pre:.2f}, cost {cost:.2e}; calls at each X: {lv}")
print("compare: uniform 1e5 recall 0.93 cost 9.7e5; segment-alone self-calling recall 0.88 cost 2.9e6")
json.dump(dict(recall=rec, precision=pre, cost=cost, calls={str(k): v for k, v in lv.items()}), open('shared_state.json', 'w'), indent=1)
