"""An evolving library of nine tiles (Jason's 'nine that spin and touch the tiles next to them, passed to a new nine').
State in nine_state.json. Training heights: 20 fixed heights in 1100-1400. Each 'gen' step:
 1. find the 3 training heights where the library's best hearing tile keeps the least slack
 2. at each, take the tile that does best there, SPIN it (rotate its gap sequence to each of its 7 positions, keep the best
    rotation) and fine-tune it (Nelder-Mead from there): new tiles grown from their neighbours
 3. keep the 9 tiles that together cover the training heights best (greedy, maximising the sum of best slack)
'init' builds the first nine (the 8 trained tiles + even spacing). 'val' scores every generation on 24 unseen heights.
Usage: python3 nine.py init | gen | val"""
import sys, json, math, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
from diet import Facet
TR = np.random.default_rng(5).uniform(1100, 1400, 20); VA = np.random.default_rng(99).uniform(1100, 1400, 24)
def stats(x, T):
    f = Facet(np.sort(np.asarray(x))); M = f.form(T); w, V = la.eigh(M, f.K); v = V[:, 0]; qK = (np.conj(v) @ f.K @ v).real
    pres = w[0] - (np.conj(v) @ f.P(T) @ v).real/qK; heard = la.eigvalsh(f.form(T, 0.1), f.K)[0] < 0
    return w[0]/pres if heard else None
col = lambda x, Ts: [stats(x, T) for T in Ts]
def best(S): return np.array([max([v for v in c if v is not None], default=np.nan) for c in zip(*S)])
def pick9(tiles, S):
    chosen = []
    for _ in range(9):
        cand = [i for i in range(len(tiles)) if i not in chosen]
        gain = lambda i: np.nansum(np.nan_to_num(best([S[j] for j in chosen + [i]]), nan=-0.01))
        chosen.append(max(cand, key=gain))
    return chosen
cmd = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else None
if cmd == 'init':
    tiles = json.load(open('tiles.json')) + [list(0.8*np.arange(8))]; S = [col(t, TR) for t in tiles]
    json.dump({'tiles': tiles, 'S': S, 'history': [list(range(9))]}, open('nine_state.json', 'w'))
    b = best(S); print(f"gen 0: training median {np.nanmedian(b)*100:.2f}%, worst {np.nanmin(b)*100:.3f}%, covered {np.mean(~np.isnan(b))*100:.0f}%")
elif cmd == 'gen':
    st = json.load(open('nine_state.json')); tiles, S = st['tiles'], st['S']; cur = st['history'][-1]
    b = best([S[i] for i in cur]); weak = np.argsort(np.nan_to_num(b, nan=-1))[:3]
    for h in weak:
        T = TR[h]; vals = [(S[i][h] if S[i][h] is not None else -1, i) for i in cur]; nb = tiles[max(vals)[1]]
        g = np.diff(nb); spins = [np.concatenate([[0], np.cumsum(np.roll(g, k))]) for k in range(len(g))]
        sv = [(stats(x, T) or -1, k) for k, x in enumerate(spins)]; k0 = max(sv)[1]; g0 = np.roll(g, k0)
        def obj(u):
            x = np.concatenate([[0], np.cumsum(0.3 + np.abs(u))])
            if x[-1] > 9.0: return 10.0
            s = stats(x, T); return -s if s is not None else 1.0
        r = minimize(obj, np.maximum(g0 - 0.3, 0.01), method='Nelder-Mead', options={'maxiter': 160})
        x = np.concatenate([[0], np.cumsum(0.3 + np.abs(r.x))]).tolist(); tiles.append(x); S.append(col(x, TR))
        print(f"  weak height {T:.2f}: library {np.nan_to_num(b[h])*100:.2f}% -> best spin {max(sv)[0]*100:.2f}% -> tuned new tile {-r.fun*100:.2f}%", flush=True)
    nxt = pick9(tiles, S); st['history'].append(nxt); json.dump(st, open('nine_state.json', 'w'))
    b2 = best([S[i] for i in nxt]); print(f"gen {len(st['history'])-1}: training median {np.nanmedian(b2)*100:.2f}%, worst {np.nanmin(b2)*100:.3f}%, covered {np.mean(~np.isnan(b2))*100:.0f}%  (tiles in play: {len(tiles)})")
elif cmd == 'val':
    st = json.load(open('nine_state.json')); tiles = st['tiles']; cache = {}
    for gi, nine in enumerate(st['history']):
        for i in nine:
            if i not in cache: cache[i] = col(tiles[i], VA)
        b = best([cache[i] for i in nine])
        print(f"gen {gi}: UNSEEN heights median {np.nanmedian(b)*100:.2f}%, worst {np.nanmin(b)*100:.3f}%, covered {np.mean(~np.isnan(b))*100:.0f}%", flush=True)
