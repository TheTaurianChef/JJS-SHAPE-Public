"""Flip the nines: mirror every tile of the latest nine (reverse its gap sequence) and compare with the original at the
same heights: margin (room/pressure along the weakest direction), hearing (delta 0.1), and the library's best margin.
Usage: python3 flipnine.py"""
import json, numpy as np
from nine import stats, VA, best
st = json.load(open('nine_state.json')); nine = [st['tiles'][i] for i in st['history'][-1]]
flip = [list(np.concatenate([[0], np.cumsum(np.diff(t)[::-1])])) for t in nine]
Ts = VA[:8]; diffs = []; O, Fl = [], []
for t, f in zip(nine, flip):
    a = [stats(t, T) for T in Ts]; b = [stats(f, T) for T in Ts]; O.append(a); Fl.append(b)
    for x, y in zip(a, b):
        if (x is None) != (y is None): diffs.append(np.inf)
        elif x is not None: diffs.append(abs(x - y))
print(f"9 tiles x {len(Ts)} unseen heights: largest difference in margin between a tile and its mirror image {max(diffs):.2e}; hearing differs at {sum(np.isinf(diffs))} of {len(diffs)} cases")
print(f"library best margin, original nine: {np.nanmedian(best(O))*100:.3f}% median; flipped nine: {np.nanmedian(best(Fl))*100:.3f}%; both together: {np.nanmedian(best(O + Fl))*100:.3f}%")
