"""Each facet a mirror (2026-12-15, Jason Viera Sr.: "Make each facet a mirror"; "a mirror pointing at another mirror ...
what happens to the growth you're missing?").
How close is a window of Hardy's Z(t) to being its own mirror? For a window of half-width h around a centre c, mirror
fidelity r(c) = |sum Z(c+u) Z(c-u)| / sum Z(c+u)^2 (1 = exact mirror, symmetric or antisymmetric). We take the BEST
centre near each height (a facet may choose where to put its mirror) and report how r falls as the window widens.
Two facing mirrors of fidelity r give 1 + r + r^2 + ... = 1/(1 - r): the reflections add up to a FINITE gain unless r = 1,
and r = 1 everywhere would force the wave to repeat like wallpaper (zeta's zeros do not).  Usage: python3 facet_mirror.py"""
import json, numpy as np, mpmath as mp
mp.mp.dps = 15
T0, T1 = 1000.0, 1060.0
sp = 2*np.pi/np.log(T0/(2*np.pi))                      # mean zero spacing ~1.24
du = sp/40
t = np.arange(T0 - 9*sp, T1 + 9*sp, du)
Zt = np.array([float(mp.siegelz(x)) for x in t])
out = []
print(f"mean zero spacing near T = {T0:.0f}: {sp:.3f}")
for h_sp in (0.5, 1, 2, 4, 8):
    k = int(round(h_sp*sp/du)); best = []
    for c0 in np.arange(T0, T1, sp):                   # one facet per zero spacing
        i0 = np.searchsorted(t, c0); rs = []
        for i in range(i0 - 20, i0 + 21):              # let the facet choose its mirror centre within +-half a spacing
            a = Zt[i+1:i+k+1]; b = Zt[i-k:i][::-1]
            rs.append(abs(np.dot(a, b))/np.sqrt(np.dot(a, a)*np.dot(b, b)))
        best.append(max(rs))
    best = np.array(best)
    out.append(dict(half_width_spacings=h_sp, median_r=float(np.median(best)), min_r=float(best.min()),
                    gain=float(1/(1 - np.median(best)))))
    print(f"   window +-{h_sp:>3} spacings: best-mirror fidelity median {np.median(best):.3f} (worst {best.min():.3f}); "
          f"two facing mirrors give a total gain 1/(1-r) = {1/(1-np.median(best)):.2f}x", flush=True)
json.dump(out, open('facet_mirror.json', 'w'), indent=1)
