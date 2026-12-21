import numpy as np, json
X = 100_000_000
sv = np.ones(X+3, bool); sv[:2] = False
for i in range(2, int((X+2)**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv[:X+1])[0]; P = P[P > 3]
p, q = P[:-1], P[1:]; sw = (q % 6) != (p % 6)
lo = sv[p+2]; up = sv[p-2]                     # lower twin / upper twin
gold = p % 6 == 1; teal = p % 6 == 5
r = dict(lower=float(sw[lo].mean()), upper=float(sw[up].mean()), gold_other=float(sw[gold & ~up].mean()),
         teal_other=float(sw[teal & ~lo].mean()), n_pairs=int(lo.sum()), all=float(sw.mean()))
print(r); json.dump(r, open('twins.json', 'w'))
