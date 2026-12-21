# Jason's prime walker: 1 step per whole number; at each prime turn by (gap since last prime) * theta.
# Turns telescope: heading at prime p = (p - 2) * theta. Compare real primes with fake ones.
import numpy as np, json
NMAX = 10_000_000
sv = np.ones(NMAX+1, bool); sv[:2] = False
for i in range(2, int(NMAX**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv)[0]
rng = np.random.default_rng(9)
def fake():
    n = np.arange(5, NMAX+1); n = n[(n % 6 == 1) | (n % 6 == 5)]
    keep = rng.random(len(n)) < 3/np.log(n)
    return np.concatenate([[2, 3], n[keep]])
def endpoints(pr, theta, Ns):
    # position after walking to N: sum over primes p<=N of (steps until next prime or N) * e^{i theta (p-2)}
    nxt = np.append(pr[1:], NMAX+1)
    out = []
    for N in Ns:
        m = pr <= N; seg = np.minimum(nxt[m], N+1) - pr[m]
        out.append(np.sum(seg*np.exp(1j*theta*(pr[m]-2))) + (pr[0]-1))  # the walk from 1 to 2 goes east
    return np.array(out)
Ns = [10**4, 10**5, 10**6, 10**7]
fakes = [fake() for _ in range(20)]
res = {}
for name, deg in [('90', 90), ('45', 45), ('40 (nine directions)', 40), ('60', 60), ('30', 30), ('golden 137.5', 360*(1-2/(1+5**.5)))]:
    th = np.radians(deg)
    r = np.abs(endpoints(P, th, Ns))/np.sqrt(Ns)
    f = np.array([np.abs(endpoints(F, th, Ns))/np.sqrt(Ns) for F in fakes])
    print(f'theta {name:22s} real |pos|/sqrtN: ' + ' '.join(f'{v:7.2f}' for v in r) +
          ' | fakes mean: ' + ' '.join(f'{v:6.2f}' for v in f.mean(0)) + ' | fakes max: ' + ' '.join(f'{v:6.2f}' for v in f.max(0)))
    res[name] = dict(deg=deg, real=r.round(3).tolist(), fake_mean=f.mean(0).round(3).tolist(), fake_max=f.max(0).round(3).tolist())
# where does the real walker head? average direction for theta = 90 and 40
for deg in [90, 45, 40]:
    th = np.radians(deg); e = endpoints(P, th, [NMAX])[0]
    print(deg, 'real endpoint angle', round(float(np.degrees(np.angle(e))) % 360, 1), 'distance', round(abs(e)))
json.dump(dict(Ns=Ns, res=res), open('walk.json', 'w'))
