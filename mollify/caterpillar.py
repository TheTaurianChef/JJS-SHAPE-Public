"""The nine crawl up the heights like a caterpillar.
 'eval': score the latest nine (unchanged) on unseen heights in windows further up, against even spacing.
 'step lo hi': one crawl step at window [lo, hi]: start from the latest nine, grow 3 new tiles at the window's weakest
               training heights (spin a neighbour tile, fine-tune), keep the best nine; score on unseen heights there.
Usage: python3 caterpillar.py eval | step lo hi"""
import sys, json, numpy as np
from scipy.optimize import minimize
from nine import stats, best, pick9
st = json.load(open('nine_state.json')); tiles = st['tiles']; nine = [tiles[i] for i in st['history'][-1]]
even = list(0.8*np.arange(8)); col = lambda x, Ts: [stats(x, T) for T in Ts]
def score(lib, Ts):
    b = best([col(t, Ts) for t in lib]); return np.nanmedian(b), np.nanmin(b), np.mean(~np.isnan(b))
if sys.argv[1] == 'eval':
    for lo, hi in ((1500, 1700), (2000, 2200), (2500, 2700)):
        Ts = np.random.default_rng(lo).uniform(lo, hi, 12)
        m, w, c = score(nine, Ts); me, we, ce = score([even], Ts)
        print(f"  heights {lo}-{hi}: nine (unchanged) median {m*100:.2f}% worst {w*100:.3f}% covered {c*100:.0f}%   |   even spacing median {me*100:.2f}% worst {we*100:.3f}% covered {ce*100:.0f}%", flush=True)
else:
    lo, hi = float(sys.argv[2]), float(sys.argv[3]); TR = np.random.default_rng(int(lo) + 1).uniform(lo, hi, 12); VA = np.random.default_rng(int(lo) + 2).uniform(lo, hi, 12)
    lib = [list(t) for t in nine]; S = [col(t, TR) for t in lib]; b = best(S)
    for h in np.argsort(np.nan_to_num(b, nan=-1))[:3]:
        T = TR[h]; vals = [(S[i][h] if S[i][h] is not None else -1, i) for i in range(len(lib))]; g = np.diff(lib[max(vals)[1]])
        sv = [(stats(np.concatenate([[0], np.cumsum(np.roll(g, k))]), T) or -1, k) for k in range(len(g))]; g0 = np.roll(g, max(sv)[1])
        def obj(u):
            x = np.concatenate([[0], np.cumsum(0.3 + np.abs(u))])
            if x[-1] > 10.0: return 10.0
            s = stats(x, T); return -s if s is not None else 1.0
        r = minimize(obj, np.maximum(g0 - 0.3, 0.01), method='Nelder-Mead', options={'maxiter': 140})
        x = list(np.concatenate([[0], np.cumsum(0.3 + np.abs(r.x))])); lib.append(x); S.append(col(x, TR))
        print(f"  weak height {T:.1f}: {np.nan_to_num(b[h])*100:.2f}% -> new tile {max(-r.fun, 0)*100:.2f}%", flush=True)
    keep = pick9(lib, S); new = [lib[i] for i in keep]
    m0, w0, c0 = score(nine, VA); m1, w1, c1 = score(new, VA)
    print(f"  unseen heights in {lo:.0f}-{hi:.0f}: before the step median {m0*100:.2f}% worst {w0*100:.3f}% covered {c0*100:.0f}%  ->  after median {m1*100:.2f}% worst {w1*100:.3f}% covered {c1*100:.0f}%")
    json.dump(new, open(f'nine_at_{int(lo)}.json', 'w'))
