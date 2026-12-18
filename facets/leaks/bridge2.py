"""Bridge inequality, prime version (Jason, 2026-12-17 09:28): sum over primes sqrt x < p <= x^2 of
(p^(ix) - x^2) / ((s-1)^(x/2) p^2), s = 1/2 + i x, versus psi(x^2) - psi(sqrt x). Also the pieces without the
(s-1)^(x/2) factor, to see what the primes contribute."""
import math, cmath
def primes(N):
    sv = bytearray([1]) * (N + 1); sv[0:2] = b"\0\0"
    for q in range(2, int(N ** .5) + 1):
        if sv[q]: sv[q*q::q] = bytearray(len(range(q*q, N + 1, q)))
    return [i for i in range(N + 1) if sv[i]]
P = primes(10 ** 6 + 10)
def psi(N):
    t = 0.0
    for q in P:
        if q > N: break
        pk = q
        while pk <= N: t += math.log(q); pk *= q
    return t
print(f"{'x':>5} {'RHS':>10} | {'|LHS|':>10} {'Re LHS':>10} | {'spin part':>17} {'-x^2 part':>10} {'|(s-1)^(x/2)|':>13}")
for x in (4, 9, 16, 25, 36, 64, 100, 400, 1000):
    lo, hi = math.isqrt(x), x * x
    ps = [p for p in P if lo < p <= hi]
    spin = sum(cmath.exp(1j * x * math.log(p)) / p ** 2 for p in ps)
    flat = -x * x * sum(1 / p ** 2 for p in ps)
    s = complex(0.5, x); C = cmath.exp((x / 2) * cmath.log(s - 1))
    L = (spin + flat) / C
    rhs = psi(hi) - psi(lo)
    print(f"{x:5d} {rhs:10.1f} | {abs(L):10.2e} {L.real:10.2e} | {spin.real:+.3f}{spin.imag:+.3f}i {flat:10.1f} {abs(C):13.2e}")
