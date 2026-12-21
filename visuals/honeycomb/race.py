# The 6k-1 vs 6k+1 race up to 1e8, and the split/inert check on the honeycomb lattice.
import numpy as np, json
X = 100_000_000
sv = np.ones(X+1, bool); sv[:2] = False
for i in range(2, int(X**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv)[0]; P = P[P > 3]
d = np.cumsum(np.where(P % 6 == 5, 1, -1))   # (6k-1 count) - (6k+1 count)
print('primes > 3 up to 1e8:', len(P), ' 6k-1:', int((P % 6 == 5).sum()), ' 6k+1:', int((P % 6 == 1).sum()))
print('lead of 6k-1 ever <= 0 after p=5?', bool((d[1:] <= 0).any()), ' min lead', int(d.min()), 'at p =', int(P[d.argmin()]), ' final lead', int(d[-1]))
# split check: every 6k+1 prime p < 2000 is a^2 - ab + b^2
sp = [int(p) for p in P[(P % 6 == 1) & (P < 2000)]]
ok = all(any(a*a - a*b + b*b == p for a in range(0, 60) for b in range(0, 60)) for p in sp)
no = any(any(a*a - a*b + b*b == int(q) for a in range(0, 60) for b in range(0, 60)) for q in P[(P % 6 == 5) & (P < 2000)])
print('every 6k+1 prime < 2000 is a norm:', ok, '| any 6k-1 prime a norm:', no)
idx = np.unique(np.logspace(0, np.log10(len(d)-1), 400).astype(int))
json.dump(dict(x=P[idx].tolist(), lead=d[idx].tolist()), open('race.json', 'w'))
