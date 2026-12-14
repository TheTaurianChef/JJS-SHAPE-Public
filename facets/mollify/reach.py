"""Spend the margin on reach (Jason Viera Sr.: "how do we increase our reach into the primes?" -> route 1).
The chain sits exactly at the ceiling (prime reach = height) and its close-prime cost is small (0.05-0.10) while the bound
has margin (0.56-0.81). Here each window's tile reaches F times past its height (F = 1, 2, 4, 8): the product-of-sums tile
is stretched so e^(span+2) = F x T0, the window length stays T0, and the four fins are searched again from the chain's fins
(hear a zero 0.2 off as often as possible, crowded heights x3, provable cost <= 0.9). Measured on the same 60 fresh heights
as cluster.py: closest distance heard, crowded vs isolated. Usage: python3 reach.py"""
import json, math, numpy as np
exec(open('cluster.py').read().split("out = []\nfor T0 in (120000, 960000):")[0])
out = []
for T0, Fs in ((120000, (1, 2, 4, 8)), (960000, (1, 2, 4))):
    print(f"window {T0:,}-{2*T0:,}", flush=True); W4 = FINS[Tidx[T0]]
    for F in Fs:
        div = 2*(math.log(T0) - 2)/(math.log(F*T0) - 2)
        try:
            r, _ = run(T0, f"reach {F}x the height", base2, 4, 2 if F == 1 else div, W4)
        except MemoryError:
            print(f"  reach {F}x: out of memory", flush=True); continue
        r['F'] = F; out.append(r); json.dump(out, open('reach.json', 'w'), indent=1)
