"""Jason's bridge inequality (2026-12-17 09:25 ET, photo):
   integral of (p^x - x^2) / ((s-1)^(x/2) * p^2)  >=  sum_{sqrt x < n <= x^2} Lambda(n) = psi(x^2) - psi(sqrt x)
x = height. Jason: try the integral over p, over x, and over the height. Conventions chosen here (not Jason's):
  (1) over p in [sqrt x, x^2], s = 1/2 + i x (the point at height x on the line)
  (2) over x' in [sqrt x, x^2] with p = x' (variable doubles as the size), s = 1/2 + i x'
  (3) over height t in [x, 2x], s = 1/2 + i t, p = x (span midpoint style: p fixed at the height)
LHS is complex in general: report |LHS| and Re LHS. RHS computed from the real primes."""
import math, mpmath as mp
mp.mp.dps = 50
def psi(N):
    N = int(N); sv = bytearray([1]) * (N + 1); sv[0:2] = b"\0\0"; t = 0.0
    for q in range(2, N + 1):
        if sv[q]:
            sv[q*q::q] = bytearray(len(range(q*q, N + 1, q)))
            pk = q
            while pk <= N: t += math.log(q); pk *= q
    return t
print(f"{'x':>4} {'RHS psi(x^2)-psi(sqrt x)':>24} {'x^2-sqrt x':>11} | {'(1) |LHS|':>11} {'(2) |LHS|':>11} {'(3) |LHS|':>11}")
for x in (4, 9, 16, 25, 36, 49, 64, 100):
    rhs = psi(x * x) - psi(math.isqrt(x))
    s = mp.mpc(0.5, x)
    f1 = lambda p: (p ** x - x ** 2) / ((s - 1) ** (mp.mpf(x) / 2) * p ** 2)
    L1 = mp.quad(f1, [mp.sqrt(x), x, x * x])
    f2 = lambda y: (y ** y - y ** 2) / ((mp.mpc(0.5, y) - 1) ** (y / 2) * y ** 2)
    L2 = mp.quad(f2, [mp.sqrt(x), x, x * x])
    f3 = lambda t: (mp.mpf(x) ** x - x ** 2) / ((mp.mpc(0.5, t) - 1) ** (mp.mpf(x) / 2) * x ** 2)
    L3 = mp.quad(f3, [x, 2 * x])
    print(f"{x:4d} {rhs:24.1f} {x*x-math.sqrt(x):11.1f} | {mp.nstr(abs(L1),3):>11} {mp.nstr(abs(L2),3):>11} {mp.nstr(abs(L3),3):>11}")
