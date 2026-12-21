import numpy as np, json
X = 100_000_000
sv = np.ones(X+1, bool); sv[:2] = False
for i in range(2, int(X**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv)[0]; P = P[P > 3]
g = np.diff(P); p = P[:-1]; r = p % 6; nr = P[1:] % 6
out = {}
for name, m in [('6k+1 (gold)', r == 1), ('6k-1 (teal)', r == 5)]:
    gg = g[m]; nn = (gg/np.log(p[m]))
    sw = np.mean(nr[m] != r[m])
    out[name] = dict(mean_gap=float(gg.mean()), mean_norm=float(nn.mean()), switch=float(sw),
                     gap2=float(np.mean(gg == 2)), gap4=float(np.mean(gg == 4)), gap6=float(np.mean(gg == 6)))
    print(f'{name}: mean gap {gg.mean():.4f}, gap/ln p {nn.mean():.4f}, next prime switches team {sw:.1%}, '
          f'gap 2: {np.mean(gg==2):.1%}, 4: {np.mean(gg==4):.1%}, 6: {np.mean(gg==6):.1%}')
# random team model: if the next prime's team were a coin flip, switch rate = 50%
# fake primes (6k+-1 coin flips with density 3/ln n), 3 sets
rng = np.random.default_rng(2)
n = np.arange(5, X+1); n = n[(n % 6 == 1) | (n % 6 == 5)]
for k in range(3):
    F = n[rng.random(len(n)) < 3/np.log(n)]; gf = np.diff(F); rf = F[:-1] % 6; nf = F[1:] % 6
    print(f'fake {k}: gold mean gap {gf[rf==1].mean():.3f} switch {np.mean(nf[rf==1]!=1):.1%} | teal mean gap {gf[rf==5].mean():.3f} switch {np.mean(nf[rf==5]!=5):.1%}')
json.dump(out, open('towers.json', 'w'))
