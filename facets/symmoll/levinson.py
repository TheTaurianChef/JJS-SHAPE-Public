"""The symmetric mollifier (2026-12-15, Jason Viera Sr.: turn the converse theorem inside out and use a mollifier that
keeps the mirror; "I think that's our key"). This is Levinson's method in Conrey's form:
  V(s) = Q(-(1/L) d/ds) zeta(s), Q(0) = 1 (Q(x) = 1 - x gives V = zeta + zeta'/L, the mirror-respecting mix),
  M(s) = sum_{h <= y} mu(h) h^(a - 1/2) h^(-s) P(log(y/h)/log y), y = T^theta, P(x) = x,
  kappa >= 1 - (1/R) log( (1/H) int |V M(a + it)|^2 dt ),  a = 1/2 - R/L, L = log T  (share of zeros proved on the line).
Computed with exact zeta on [T, T + H]. Compared: Levinson Q(x) = 1 - x; a tuned linear Q; and Q = 1 (plain mollified
zeta, no mirror mix: the same formula then proves nothing about the line, shown for scale). Usage: python3 levinson.py"""
import json, math, numpy as np, mpmath as mp
from sympy import mobius
mp.mp.dps = 15
T, H, dt = 1000.0, 200.0, 0.1
L = math.log(T); R = 1.3; a = 0.5 - R/L
ts = np.arange(T, T + H, dt)
Z0 = [mp.zeta(mp.mpc(a, t)) for t in ts]; Z1 = [mp.zeta(mp.mpc(a, t), derivative=1) for t in ts]
Z2 = [mp.zeta(mp.mpc(a, t), derivative=2) for t in ts]
def Vvals(q1, q2=0.0):   # Q(x) = 1 + q1 x + q2 x^2 with x -> -(1/L) d/ds
    return np.array([complex(z0 - q1*z1/L + q2*z2/L**2) for z0, z1, z2 in zip(Z0, Z1, Z2)])
def Mvals(theta):
    y = T**theta; hs = [h for h in range(1, int(y) + 1) if mobius(h) != 0]
    c = np.array([int(mobius(h))*h**(-0.5)*math.log(y/h)/math.log(y) for h in hs])
    lh = np.log(np.array(hs, float))
    return np.exp(-1j*np.outer(ts, lh)) @ c          # h^(-1/2 - it) times coefficients
out = {}
print(f"T = {T:.0f}-{T+H:.0f}, L = {L:.2f}, R = {R}, a = 1/2 - R/L = {a:.3f}")
print("  Q(x)              theta  mollifier length  mean |V M|^2   kappa bound")
for theta in (0.3, 0.5, 0.6):
    M = Mvals(theta)
    for name, q1 in (("1 (no mirror mix)", 0.0), ("1 - x (Levinson)", -1.0), ("1 - 0.5x", -0.5), ("1 - 1.5x", -1.5)):
        I = float(np.mean(np.abs(Vvals(q1)*M)**2)); k = 1 - math.log(I)/R
        out[f'{theta}-{name}'] = dict(I=I, kappa=k)
        print(f"  {name:17s} {theta:4.1f}   {int(T**theta):6d}           {I:8.4f}       {k:+.3f}", flush=True)
json.dump(out, open('levinson.json', 'w'), indent=1)
