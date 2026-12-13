"""Three sets of nines: the latest nine, each tile rotated on its axis (gap sequence cycled) by 2 and by 4 positions
(about a third and two thirds of a turn for 7 gaps); flips come free by the mirror symmetry. Library of 27 vs the nine,
on unseen heights near 1100-1400 and 2500-2700: coverage, median and worst margin.
Usage: python3 rotnine.py"""
import json, numpy as np
from nine import stats, best
st = json.load(open('nine_state.json')); nine = [st['tiles'][i] for i in st['history'][-1]]
rot = lambda t, k: list(np.concatenate([[0], np.cumsum(np.roll(np.diff(t), k))]))
sets = {'nine': nine, '27 (rotated by 0, 2, 4)': nine + [rot(t, 2) for t in nine] + [rot(t, 4) for t in nine]}
for lo, hi, seed in ((1100, 1400, 99), (2500, 2700, 2502)):
    Ts = np.random.default_rng(seed).uniform(lo, hi, 14)
    cols = {}
    for name, lib in sets.items():
        S = [[stats(t, T) for T in Ts] for t in lib]; b = best(S); cols[name] = b
        print(f"  heights {lo}-{hi}, {name:24s}: covered {np.mean(~np.isnan(b))*100:3.0f}%  median {np.nanmedian(b)*100:5.2f}%  worst {np.nanmin(b)*100:6.3f}%", flush=True)
    a, b2 = cols['nine'], cols['27 (rotated by 0, 2, 4)']; gain = b2[~np.isnan(a)]/a[~np.isnan(a)]
    print(f"     where the nine already hear, the 27 add a median factor x{np.median(gain):.2f} to the margin; newly covered heights: {int(np.sum(np.isnan(a) & ~np.isnan(b2)))}")
