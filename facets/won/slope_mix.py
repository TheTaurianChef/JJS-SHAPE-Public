"""W as an operator: mixing in zeta's slope (2026-12-15, Jason Viera Sr.: euro = (log p / 2 pi) * 1.5 * (W - 1), "What would
make W make a difference" -> W = how much of zeta' is mixed in).  G_c(s) = zeta(s) + c zeta'(s), c = k / L, L = log(T/2pi).
Track every zero of zeta in [1000, 1020] as c moves away from 0 (homotopy, Newton with zeta''), and record where it goes.
Facts checked: (1) d rho / dc = -zeta'(rho) / (zeta'(rho) + c zeta''(rho)) = -1 at c = 0: every SIMPLE zero starts moving
horizontally at unit speed; a MULTIPLE zero (zeta' = 0 too) would stay put for every c: the family is a multiplicity
detector.  (2) where the zeros end up: Levinson's choice is c of order 1/L; c -> infinity gives the zeros of zeta'
(Speiser: RH <=> zeta' has no zeros with 0 < Re s < 1/2).  Usage: python3 slope_mix.py [1|-1]"""
import json, numpy as np, mpmath as mp
mp.mp.dps = 15
Z0 = np.load('../../data/zeros1500.npy'); g = Z0[(Z0 > 1000) & (Z0 < 1020)]
L = float(mp.log(1010/(2*mp.pi)))
def G(s, c): return mp.zeta(s) + c*mp.zeta(s, derivative=1)
def dG(s, c): return mp.zeta(s, derivative=1) + c*mp.zeta(s, derivative=2)
def newton(s, c):
    if s is None or s.real < -1.5 or s.real > 2.5: return None      # escaped the strip: stop tracking
    for _ in range(25):
        step = G(s, c)/dG(s, c); s -= step
        if s.real < -1.5 or s.real > 2.5 or abs(step) > 5: return None
        if abs(step) < 1e-12: break
    return s
out = {}
speed = []
for gam in g:
    r0 = mp.mpc(0.5, gam); h = 1e-6
    r1 = newton(r0, h); speed.append(complex((r1 - r0)/h))
sp = np.array(speed)
print(f"{len(g)} zeros in (1000, 1020), L = {L:.3f}")
print(f"initial velocity d rho/dc: real part mean {sp.real.mean():.6f}, imag mean {sp.imag.mean():.2e} (prediction -1, 0)")
out['initial_velocity'] = [sp.real.mean(), sp.imag.mean()]
print("  k (c = k/L) | mean Re(rho) - 1/2 | min      | max      | zeros left of line | right of line")
import sys
for sign in ([int(a) for a in sys.argv[1:]] or (1, -1)):
    track = [mp.mpc(0.5, x) for x in g]
    for k in (0.1, 0.25, 0.5, 1, 2, 4):
        c = sign*k/L
        # walk c up in small steps from the previous level
        prev = out.get(f'_{sign}_prev', 0.0)
        for cc in np.linspace(prev, c, 10)[1:]:
            track = [newton(s, cc) if s is not None else None for s in track]
        out[f'_{sign}_prev'] = c
        live = [s for s in track if s is not None and -1.5 <= s.real <= 2.5]; esc = len(track) - len(live)
        re = np.array([float(s.real) - 0.5 for s in live]) if live else np.array([np.nan])
        out[f'k={sign*k}'] = dict(mean=float(np.nanmean(re)), min=float(np.nanmin(re)), max=float(np.nanmax(re)),
                                  left=int((re < -1e-9).sum()), right=int((re > 1e-9).sum()), escaped=esc)
        print(f"  {sign*k:7.2f}     | {np.nanmean(re):+.4f}           | {np.nanmin(re):+.4f}  | {np.nanmax(re):+.4f}  | {int((re < -1e-9).sum()):2d}                 | {int((re > 1e-9).sum()):2d}   (escaped strip: {esc})")
out = {k: v for k, v in out.items() if not k.startswith('_')}
json.dump(out, open(f"slope_mix{''.join(sys.argv[1:])}.json", 'w'), indent=1, default=float)
