"""Open step, attempted ourselves (2026-12-14, Jason Viera Sr.: "see if we can try to do it ourselves").
Reduction: the far zeros' own-pair terms carry weight T^(2 alpha (beta - 1/2)) at the top alpha = a of a kernel's dip.
A positive tip only moves this to its own top (its own terms sit on BOTH sides of Montgomery's identity and cancel),
so any kernel dipping negative up to a needs far zeros rarer than T^(-2a(beta - 1/2)): a zero-density bound
N(sigma, T) = o(T^(1 - c (sigma - 1/2))) near the line with c > 2a.  BGSTB's classical case needs c = 2 (the Density
Hypothesis, little-o, their (1.6)).  Proved: c < 1 (Jutila), c < 8/7 (Conrey, announced).
This script: the share each dip width a buys, i.e. what a density constant c = 2a would be worth."""
import json
from beyond_edge import solve
out = []
for a in (1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0):
    s = solve(a, 'a' if a == 1.0 else 'b')
    out.append(dict(a=a, c_needed=2*a, share=s))
    print(f"dip up to a = {a:4.2f}: needs density constant c > {2*a:.1f}; simple share {s:.5f}", flush=True)
json.dump(out, open('density_tradeoff.json', 'w'), indent=1)
