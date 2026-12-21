# Barcode lineup: six spectra on one ruler, and the explicit-formula "checksum" decoder.
import numpy as np, json
from scipy.special import loggamma
rng = np.random.default_rng(2026_12_21)
Z = np.load('../../data/zeros1500.npy')
th = np.array(json.load(open('../nucleus/nucleus.json'))['th_eV'])
NB = 222                                  # bars per strip (thorium has 222 measured s-wave levels)

def Nsmooth(t):                           # zeta's smooth zero count: theta(t)/pi + 1
    th_ = np.imag(loggamma(0.25 + 0.5j*t)) - 0.5*t*np.log(np.pi)
    return th_/np.pi + 1
tg = np.linspace(1, 3000, 300001); Ng = Nsmooth(tg)
Ninv = lambda s: np.interp(s, Ng, tg)

def unfold_poly(x, deg=3):
    x = np.sort(x); k = np.arange(1, len(x)+1)
    p = np.polyfit(x, k, deg); return np.polyval(p, x)
def to_ruler(s):                          # unit-spaced s -> zeta heights, starting where the zeros start
    s = np.asarray(s, float); s = s - s[0] + Nsmooth(Z[0]); return Ninv(s)

# 1 zeros
zeros = Z[:NB]
# 2 hydrogen: levels -1/n^2 (raw), unfolded = n (one level per n)
n = np.arange(1, NB+1); hyd_raw = 1 - 1/n**2
hyd = to_ruler(n.astype(float))
# 3 guitar: overtones f_k = k f0 (equal), unfolded = k
gtr = to_ruler(np.arange(NB, dtype=float))
# 4 random (Poisson)
rnd_raw = np.cumsum(rng.exponential(1, NB)); rnd = to_ruler(rnd_raw)
# 5 chaotic: GUE eigenvalues, middle of the semicircle, unfolded by the semicircle count
M = 800; A = (rng.normal(size=(M, M)) + 1j*rng.normal(size=(M, M)))/2; H = (A + A.conj().T)/np.sqrt(2*M)
ev = np.sort(np.linalg.eigvalsh(H)); R = np.sqrt(2)  # semicircle radius for this scaling
c = np.clip(ev/ (np.sqrt(2)*1.0), -1, 1)
# empirical: fit semicircle radius from data
R = np.max(np.abs(ev)); c = np.clip(ev/R, -1, 1)
Ns = M*(0.5 + (c*np.sqrt(1-c**2) + np.arcsin(c))/np.pi)
mid = (M - NB)//2; gue = to_ruler(Ns[mid:mid+NB])
# 6 thorium-232 measured resonances (real heavy nucleus)
thr = to_ruler(unfold_poly(th, 3))

raw = {
 'zeros': zeros, 'hydrogen': hyd_raw, 'guitar': np.arange(1, NB+1, dtype=float),
 'random': rnd_raw, 'chaos': ev[mid:mid+NB], 'thorium': np.sort(th)}
ruler = {'zeros': zeros, 'hydrogen': hyd, 'guitar': gtr, 'random': rnd, 'chaos': gue, 'thorium': thr}

def spacings(t):
    s = Nsmooth(t); d = np.diff(s); return d/d.mean()

# checksum decoder
u = np.linspace(np.log(1.5), np.log(60), 3000); x = np.exp(u)
T = Z[NB-1]
def decode(t):
    w = np.exp(-(t/(0.55*T))**2)
    return -(w[None, :]*np.cos(np.outer(u, t))).sum(1)
pp = []  # prime powers to 60
for p in [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59]:
    q = p
    while q <= 60: pp.append((q, p)); q *= p
pp.sort()
def score(D):
    from scipy.signal import find_peaks
    pk, _ = find_peaks(D); top = pk[np.argsort(D[pk])[::-1][:12]]
    hits = sum(min(abs(u[i]-np.log(q)) for q, _ in pp) < 0.02 for i in top)
    # correlation with the ideal signal sum Lambda(n)/sqrt(n) bumps
    ideal = sum(np.log(p)/np.sqrt(q)*np.exp(-((u-np.log(q))/0.012)**2) for q, p in pp)
    return hits, float(np.corrcoef(D, ideal)[0, 1])
out = {'NB': NB, 'u': u[::3].round(5).tolist(), 'pp': pp, 'strips': {}}
for k in ruler:
    D = decode(ruler[k]); h, r = score(D)
    sp = spacings(ruler[k]) if k != 'zeros' else spacings(zeros)
    near = float((sp < 0.25).mean())
    out['strips'][k] = {'raw': np.round(raw[k], 6).tolist(), 'ruler': np.round(ruler[k], 4).tolist(),
                        'decode': np.round(D[::3]/np.abs(D).max(), 4).tolist(), 'hits12': int(h), 'corr': round(r, 3),
                        'near': round(near, 3), 'sd': round(float(sp.std()), 3)}
    print(f'{k:9s} top-12 peaks on prime powers {h:2d}/12  corr {r:+.3f}  near-collisions {near:.1%}  gap sd {sp.std():.2f}')
# zeros with 1500 bars, for the sharp version
T2 = Z[-1]; w = np.exp(-(Z/(0.55*T2))**2); D2 = -(w[None, :]*np.cos(np.outer(u, Z))).sum(1)
h2, r2 = score(D2); print('zeros1500 hits', h2, 'corr', round(r2, 3))
out['zeros1500'] = {'decode': np.round(D2[::3]/np.abs(D2).max(), 4).tolist(), 'hits12': int(h2), 'corr': round(r2, 3)}
# robustness: 20 GUE / random draws
def many(kind):
    rs = []
    for i in range(20):
        if kind == 'random': t = to_ruler(np.cumsum(rng.exponential(1, NB)))
        else:
            A = (rng.normal(size=(M, M)) + 1j*rng.normal(size=(M, M)))/2; H = (A + A.conj().T)/np.sqrt(2*M)
            e = np.sort(np.linalg.eigvalsh(H)); R = np.max(np.abs(e)); c = np.clip(e/R, -1, 1)
            Ns = M*(0.5 + (c*np.sqrt(1-c**2) + np.arcsin(c))/np.pi); t = to_ruler(Ns[mid:mid+NB])
        rs.append(score(decode(t)))
    return rs
for kind in ['random', 'chaos']:
    rs = many(kind); print(kind, '20 draws: hits', [a for a, _ in rs], 'corr max', max(b for _, b in rs))
json.dump(out, open('barcode.json', 'w'))
