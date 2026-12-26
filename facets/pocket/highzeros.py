"""The one-off hunt, high up (Jason Viera Sr.). Pre-registered plan: notes/2026-12-26-highzeros.md (with the 7-family
amendments). Zeros: blocks of 10,000 consecutive zeros near 1e6, 1e8, 1e10 computed with rs.c (Riemann-Siegel, long double,
C0-C2), checked by Rosser blocks and mpmath spot checks. Low table: 22,491 zeros to 20,000 (as in oneoffs.py)."""
import numpy as np, json, math, mpmath as mp, sys
from math import pi
from scipy.linalg import eigh_tridiagonal
rng = np.random.default_rng(1226)
mp.mp.dps = 40
BLOCKS = {'1e6': '/tmp/hz_1e6.txt', '1e8': '/tmp/hz_1e8.txt', '1e10': '/tmp/hz_1e10.txt'}
if len(sys.argv) > 1: BLOCKS = {k: BLOCKS[k] for k in sys.argv[1:]}
LOGS = {k: v.replace('.txt', '.log') for k, v in BLOCKS.items()}
def gue_gaps(total, n=1500):
    out = []
    while sum(map(len, out)) < total:
        d = rng.normal(0, np.sqrt(2), n); o = np.sqrt(rng.chisquare(2*np.arange(n-1, 0, -1)))
        ev = eigh_tridiagonal(d/np.sqrt(2), o/np.sqrt(2), eigvals_only=True)/np.sqrt(4*n)
        ev = ev[(ev > -0.6) & (ev < 0.6)]
        F = n*(ev*np.sqrt(1 - ev**2) + np.arcsin(ev))/pi
        out.append(np.diff(F))
    return np.concatenate(out)[:total]
def stats(g):
    return dict(min_gap=g.min(), max_gap=g.max(), n_below_01=int((g < 0.1).sum()), tight_triple=(g[:-1] + g[1:]).min())
def gap_tests(g, runs=200):
    S = stats(g); null = [stats(gue_gaps(len(g))) for _ in range(runs)]; out = {}
    for k in S:
        v = np.array([x[k] for x in null])
        if k in ('min_gap', 'tight_triple'): p = (1 + (v <= S[k]).sum())/(1 + len(v))
        elif k == 'max_gap': p = (1 + (v >= S[k]).sum())/(1 + len(v))
        else: p = 2*min(1 + (v >= S[k]).sum(), 1 + (v <= S[k]).sum())/(1 + len(v))
        out[k] = dict(zeta=float(S[k]), gue_median=float(np.median(v)), gue_5_95=[float(np.percentile(v, 5)), float(np.percentile(v, 95))],
                      p=float(min(p, 1)))
    return out, null
def bonf(d, M): return float(1 - (1 - 2*d)**M) if d < 0.5 else 1.0
def engine(d, M):  # coincidence engine: one value, every integer/grid point a target -> 2d; with M tries -> bonf
    return float(min(1, 2*d)), bonf(d, M)
res = {'blocks': {}}
# ---------------- low table (for the 7-family tests and the 9/8 test)
th = lambda t: t/2*np.log(t/(2*pi)) - t/2 - pi/8 + 1/(48*t) + 7/(5760*t**3)
hi = np.load('../data/zeros1500.npy'); raw = np.load('../facets/halo/zeta_zeros_20000.npy')
low = np.sort(np.r_[hi, raw[raw > hi[-1] + 0.3]]); glow = np.diff(th(low)/pi)
# ---------------- high blocks
for name, f in BLOCKS.items():
    lines = [l.split() for l in open(f).read().split('\n') if l.strip()]
    zs = [l[0] for l in lines]; x = np.array([float(l[1]) for l in lines]); gi = np.array([int(l[2]) for l in lines])
    g = np.diff(x); log = open(LOGS[name]).read().split()
    kv = dict(zip(log[::2], log[1::2])) if False else None
    L = open(LOGS[name]).read().split()
    info = dict(n=len(zs), t_from=zs[0], t_to=zs[-1], gram_intervals=int(L[L.index('expected')+1]),
                gram_failures=int(L[L.index('gram_intervals_not_one')+1]), rosser_rescans=int(L[L.index('rosser_blocks_rescanned')+1]),
                rosser_unresolved=int(L[L.index('unresolved')+1]), count_ok=int(L[L.index('zeros')+1]) == int(L[L.index('expected')+1]))
    info['gram_failure_rate'] = info['gram_failures']/info['gram_intervals']
    gt, null = gap_tests(g)
    k = int(np.argmin(g)); j = int(np.argmax(g))
    info['closest_pair'] = [zs[k], zs[k+1], float(g[k])]; info['largest_gap_at'] = [zs[j], zs[j+1], float(g[j])]
    # precision events P1-P4 (P5 not applicable high up: all ratios ~ 1)
    Q = sorted({p**e for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97) for e in range(1, 7) if p**e <= 100})
    Z = [mp.mpf(s) for s in zs]; gaps_t = np.r_[np.diff([float(z - Z[0]) for z in Z]), 0.3]
    def frac_d(vals): fr = np.array([float(v - mp.nint(v)) for v in vals]); return fr
    ev = {}
    # P1: gamma log q / 2pi near an integer
    best = (1, None); fr_all = {}
    for q in Q:
        c = mp.log(q)/(2*mp.pi); fr = frac_d([z*c for z in Z]); fr_all[q] = (fr, float(c))
        i = int(np.argmin(np.abs(fr)))
        if abs(fr[i]) < best[0]: best = (abs(fr[i]), dict(zero=zs[i], q=q))
    ev['P1'] = (best, len(Z)*len(Q), lambda J: min(np.abs(((fr_all[q][0] + J*fr_all[q][1] + 0.5) % 1) - 0.5).min() for q in Q))
    # P2: near a Gram point = x fractional part (block starts at a Gram point)
    fr = x - np.round(x); i = int(np.argmin(np.abs(fr)))
    dth = np.array([float(0.5*mp.log(z/(2*mp.pi))/mp.pi) for z in Z[:1]])[0]
    ev['P2'] = ((abs(fr[i]), dict(zero=zs[i])), len(Z), lambda J: np.abs(((fr + J*dth + 0.5) % 1) - 0.5).min())
    # P3: near a multiple of pi
    fr3 = frac_d([z/mp.pi for z in Z]); i = int(np.argmin(np.abs(fr3)))
    ev['P3'] = ((abs(fr3[i]), dict(zero=zs[i])), len(Z), lambda J: np.abs(((fr3 + J/pi + 0.5) % 1) - 0.5).min())
    # P4: near an integer
    fr4 = frac_d(Z); i = int(np.argmin(np.abs(fr4)))
    ev['P4'] = ((abs(fr4[i]), dict(zero=zs[i])), len(Z), lambda J: np.abs(((fr4 + J + 0.5) % 1) - 0.5).min())
    pe = {}
    for kk, ((d, where), M, jit) in ev.items():
        nullv = np.array([jit(rng.uniform(-0.25, 0.25, len(Z))*gaps_t) for _ in range(100)])
        e1, eM = engine(d, M)
        pe[kk] = dict(closest=float(d), where=where, tests=M, p_uniform=bonf(d, M), p_jitter=float((1 + (nullv <= d).sum())/101),
                      engine_one_value='1 in %.0f' % (1/e1), engine_with_all_tries='1 in %.1f' % (1/eM))
        print(name, kk, pe[kk], flush=True)
    # S4 9/8 share
    r = g[1:]/g[:-1]; share = float(np.mean((np.abs(r - 9/8) < 0.01*9/8) | (np.abs(r - 8/9) < 0.01*8/9)))
    res['blocks'][name] = dict(info=info, gap_events=gt, precision_events=pe, share_98=share,
                               gue_share_98=[float(np.mean((np.abs(q[1:]/q[:-1] - 9/8) < 0.01125) | (np.abs(q[1:]/q[:-1] - 8/9) < 0.01*8/9))) for q in [gue_gaps(len(g)) for _ in range(200)]])
    print(name, info, {k: v['zeta'] for k, v in gt.items()}, {k: v['p'] for k, v in gt.items()}, flush=True)
# ---------------- 7-family: each target its own test
T = [6, 7, 9, 28, 126, 210, 344, 357, 496, 504, 1332, 8128]
rk = np.argsort(np.argsort(glow))/len(glow)   # percentile of each gap
fam = {}
H = [mp.mpf(repr(float(v))) for v in hi]
for N in T:
    ways = {}
    if low[0] < N < low[-1]:   # S1 height, low table
        k = np.searchsorted(low, N); d = min(abs(N - low[k-1]), abs(low[k] - N)); gap = low[k] - low[k-1]
        u = d/gap; ways['S1_height'] = dict(dist=float(d), in_gaps=float(u), p=float(min(1, 2*u)))
    for b, B in res['blocks'].items():   # S1 in high blocks: N*10^k inside the block
        lo_, hi_ = float(B['info']['t_from']), float(B['info']['t_to'])
        for e in range(0, 12):
            if lo_ <= N*10**e <= hi_: ways[f'S1_height_{b}'] = dict(target=N*10**e, note='in range')
    if N < len(glow):   # S2 gap after zero number N
        q = rk[N-1]; ways['S2_index_gap'] = dict(gap=float(glow[N-1]), percentile=float(q), p=float(min(1, 2*min(q, 1-q))))
    c = mp.log(N)/(2*mp.pi); fr = np.array([float(h*c - mp.nint(h*c)) for h in H]); i = int(np.argmin(np.abs(fr)))
    d = abs(fr[i]); nullv = np.array([np.abs(((fr + rng.uniform(-0.25, 0.25, len(fr))*np.r_[np.diff(hi), 1]*float(c) + 0.5) % 1) - 0.5).min() for _ in range(100)])
    ways['S3_logline'] = dict(zero=float(hi[i]), dist=float(d), p=bonf(d, len(H)), p_jitter=float((1 + (nullv <= d).sum())/101))
    ps = [w['p'] for w in ways.values() if 'p' in w]
    fam[N] = dict(ways=ways, n_ways=len(ps), p_test=float(min(1, min(ps)*len(ps))))
    print('target', N, fam[N], flush=True)
# 9/8 as its own test: low table + 3 blocks
sh = {}
for name, g in [('low', glow)] + [(b, None) for b in res['blocks']]:
    if g is None:
        s = res['blocks'][name]['share_98']; v = np.array(res['blocks'][name]['gue_share_98'])
    else:
        r = g[1:]/g[:-1]; s = float(np.mean((np.abs(r - 9/8) < 0.01125) | (np.abs(r - 8/9) < 0.01*8/9)))
        v = np.array([float(np.mean((np.abs(q[1:]/q[:-1] - 9/8) < 0.01125) | (np.abs(q[1:]/q[:-1] - 8/9) < 0.01*8/9))) for q in [gue_gaps(len(g)) for _ in range(200)]])
    p = 2*min(1 + (v >= s).sum(), 1 + (v <= s).sum())/(1 + len(v))
    sh[name] = dict(share=s, gue_median=float(np.median(v)), p=float(min(1, p)))
fam['9/8'] = dict(ways=sh, n_ways=4, p_test=float(min(1, min(x['p'] for x in sh.values())*4)))
print('9/8', fam['9/8'], flush=True)
res['seven_family'] = {str(k): v for k, v in fam.items()}
for b in res['blocks']: res['blocks'][b].pop('gue_share_98')
json.dump(res, open('highzeros.json', 'w'), indent=1, default=float)
