"""Jason's weight (s-1) t^2 / sqrt x on the red shells, s = 1/2 + it, x the prime power n.
(s-1) t^2 is the same for every n at a height (a rescaling of size ~t^3); 1/sqrt n moves the sum from Re s = 1/2 to
Re s = 1. Along the weak direction: swing of the red shell before and after (relative to its own typical size), and
how strongly one zero affects each sum: a zero at 1/2 + delta + i gamma enters a sum over n in [a, b] with
n^{-sigma} weights through int_{log a}^{log b} e^{(1/2 + delta - sigma) u} du; the change from delta = 0 to delta = 0.1
against the sum's own swing says whether the sum can still hear it.
Usage: python3 weight.py T_lo T_hi spacing heights"""
import sys, math, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open('primealong.py').read().split("thetas = ")[0])
lo, hi = math.sqrt(Tlo), Tlo**0.9; red = (LN >= math.log(lo)) & (LN < math.log(hi))
rows = []
for T in np.linspace(Tlo, Thi, NH):
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real; tm = terms(v, T)/nv
    s = complex(0.5, T); scale = abs((s - 1)*T**2)
    rows.append([tm[red].sum(), (tm[red]*np.exp(-LN[red]/2)).sum(), scale])
R = np.array(rows)
for name, j in (("red shell, critical line (as now)", 0), ("red shell with 1/sqrt x (Re s = 1)", 1)):
    print(f"  {name:36s} typical size {np.sqrt(np.mean(R[:,j]**2)):.4f}   swing {R[:,j].std():.4f}   swing / size {R[:,j].std()/np.sqrt(np.mean(R[:,j]**2)):.2f}")
print(f"  the factor (s-1) t^2 at these heights: {R[:,2].min():.3g} .. {R[:,2].max():.3g} (same for every prime, so it only rescales)")
a, b = math.log(lo), math.log(hi); I = lambda c: (math.exp(c*b) - math.exp(c*a))/c if abs(c) > 1e-12 else b - a
for sig, name in ((0.5, "critical line"), (1.0, "with 1/sqrt x")):
    on, off = I(0.5 - sig), I(0.6 - sig)
    print(f"  one zero moved 0.1 off the line changes its weight in the {name:13s} sum by {off/on:6.2f}x (from {on:.3f} to {off:.3f})")
