"""One-sided cost of the wobble net. A knot v fails at height T only if the prime part pushes DOWN past the pressure:
-p_v(T) >= pi_v(T). With Y(T) = max over knots of -p_v(T)/pi_v(T), the net fails iff Y >= 1. Reports for the net
(sampled knots, J jitter levels) and for one knot:
  two-sided Markov   E[max p^2/pi^2]                (what the previous run used)
  one-sided Markov   E[(Y)_+^2]                     (only downward pushes count)
  Cantelli           Var Y / (Var Y + (1 - E Y)^2)   (uses the mean and spread of Y; valid when E Y < 1)
Usage: python3 oneside.py T_lo T_hi spacing heights J samples"""
import sys, math, numpy as np
J, S = int(sys.argv[5]), int(sys.argv[6]); sys.argv = sys.argv[:5]
import fixeddir as F
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, a = 16, 0.5; n1 = F.n - 1; jj = np.arange(n1) - (n1 - 1)/2
def vec(angles):
    v = np.conj(np.poly(np.exp(1j*np.asarray(angles)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
rng = np.random.default_rng(5)
th0 = rng.integers(0, M, S)*(Dl/M) - Dl/2; lev = (rng.integers(0, J, (S, n1)) - (J - 1)/2)*(2*a*Dl/(J - 1))
V = np.array([vec(t + jj*Dl + l) for t, l in zip(th0, lev)]); P = np.array(F.Ps); M0 = np.array(F.M0)
pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pi = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv
R = -pv/pi                                     # downward push relative to that knot's pressure
def report(name, Rm):
    Y = Rm.max(0) if Rm.ndim == 2 else Rm
    two = np.mean((Rm**2).max(0) if Rm.ndim == 2 else Rm**2); one = np.mean(np.clip(Y, 0, None)**2)
    m, v = Y.mean(), Y.var(); cant = v/(v + (1 - m)**2) if m < 1 else float('nan')
    print(f"  {name:22s} two-sided {two:6.3f}   one-sided {one:6.3f}   Cantelli {cant:6.3f}   (E Y {m:+.3f}, sd {math.sqrt(v):.3f}, max Y {Y.max():.3f})")
print(f"T in [{F.Tlo:g},{F.Thi:g}], n = {F.n}, wobble net J = {J}, {S} sampled knots, {len(F.Ts)} heights")
report("one knot (average)", R[0]); 
report(f"net ({S} knots)", R)
