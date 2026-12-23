# Do the pure note's zeros and its mirror's zeros avoid each other? (Jason Viera Sr. & Claude, 23 Dec 2026)
# Mirror zeros = zeros of L(s, chi mod 5) at negative height, reflected.
import numpy as np, glob, json, subprocess
rng = np.random.default_rng(11)
D = np.concatenate([np.loadtxt(f) for f in sorted(glob.glob('av[1-4].txt'))])
D = D[np.argsort(D[:, 0])]; T, A, B = D.T

def refine(f_col, i):
    # bisect on the C evaluator would be exact; linear interpolation on a 0.05 grid is enough for positions to ~1e-4 of a gap
    return T[i] - f_col[i]*(T[i+1]-T[i])/(f_col[i+1]-f_col[i])
def zeros(f):
    i = np.nonzero(np.sign(f[:-1])*np.sign(f[1:]) < 0)[0]
    i = i[np.diff(T)[i] < 0.06]                      # drop joins between chunks
    return refine(f, i)
za, zb = zeros(A), zeros(B)
def N(t): return t/(2*np.pi)*np.log(5*t/(2*np.pi*np.e)) + 0.25 * 0   # main term of the zero count for q = 5
print(f'zeros found: pure {len(za)}, mirror {len(zb)}; main-term count to {T[-1]:.0f}: {N(T[-1]):.0f}')
u = lambda z: z/(2*np.pi)*np.log(5*z/(2*np.pi*np.e))   # unfold to mean spacing 1
ua, ub = u(za[za > 5]), u(zb[zb > 5])

def share(a, b):
    idx = np.searchsorted(b, a); return np.mean(np.diff(idx) > 0)
def relpos(a, b):
    # for each a-gap holding exactly one b point: where it sits, 0..1
    k = np.searchsorted(a, b) - 1; ok = (k >= 0) & (k < len(a)-1)
    k, bb = k[ok], b[ok]; cnt = np.bincount(k, minlength=len(a)-1)
    one = cnt[k] == 1
    return (bb[one] - a[k[one]])/(a[k[one]+1]-a[k[one]])

real = share(ua, ub)
slid = np.array([share(ua, ub + rng.uniform(0, 1)) for _ in range(400)])
far = np.array([share(ua, ub[(ub > ua[0]+s)] - s) for s in rng.uniform(50, 500, 200)])   # mirror moved far along (different height)
print(f'share of pure gaps holding a mirror zero: real {real:.4f}')
print(f'  mirror slid within a gap: {slid.mean():.4f} +- {slid.std():.4f}  -> real is {(real-slid.mean())/slid.std():+.1f} sigma')
print(f'  mirror taken from a far-away height: {far.mean():.4f} +- {far.std():.4f} -> {(real-far.mean())/far.std():+.1f} sigma')
# by height band
for lo, hi in [(0, 2000), (2000, 5000), (5000, 10000), (10000, 15000), (15000, 20000)]:
    m = lambda z, Z: z[(Z > lo) & (Z < hi)]
    a = m(ua, za[za > 5]); b = m(ub, zb[zb > 5])
    sl = np.mean([share(a, b + rng.uniform(0, 1)) for _ in range(100)])
    print(f'  t {lo}-{hi}: {len(a)} gaps, real {share(a, b):.4f} vs slid {sl:.4f}')
rp = relpos(ua, ub); h, _ = np.histogram(rp, bins=10, range=(0, 1))
rps = relpos(ua, ub + rng.uniform(0, 1)); hs, _ = np.histogram(rps, bins=10, range=(0, 1))
print('where the single mirror zero sits inside a pure gap (10 bins, share):')
print('  real ', np.round(h/h.sum(), 3)); print('  slid ', np.round(hs/hs.sum(), 3))
# nearest-neighbour distance between the two sets
d = np.abs(ub[:, None] - ua[None, :]) if len(ua) < 3000 else None
ia = np.searchsorted(ua, ub).clip(1, len(ua)-1); nn = np.minimum(abs(ub-ua[ia]), abs(ub-ua[ia-1]))
iz = np.searchsorted(ua, ub + 0.5).clip(1, len(ua)-1); nns = np.minimum(abs(ub+0.5-ua[iz]), abs(ub+0.5-ua[iz-1]))
for c in (0.02, 0.05, 0.1):
    print(f'  share of mirror zeros within {c} of a pure zero: real {np.mean(nn < c):.4f}, shifted by half {np.mean(nns < c):.4f}, independent-uniform {2*c:.4f}')
json.dump(dict(real=real, slid=[slid.mean(), slid.std()], far=[far.mean(), far.std()], hist=h.tolist(), hist_slid=hs.tolist(),
               n_pure=len(za), n_mirror=len(zb)), open('avoid.json', 'w'))
np.save('zeros_pm.npy', np.array([za, zb], dtype=object), allow_pickle=True)
