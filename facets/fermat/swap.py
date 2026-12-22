import numpy as np, math, json, mpmath as mp
out = {}
# (1) literal
p, k = 7, 2
for beta in (None, 0.6, 0.75):
    row = []
    for X in (10, 100, 10**4, 10**6):
        C = sum(1 for x in range(1, X + 1) if (x**3 + 1) % p)
        e = 0.5 if beta is None else 0.5 - beta
        logN = math.log(p) + (p - 1)*math.log(k) + (X**e)*math.log(C)
        row.append((X, logN/math.log(10)))
    out[f'literal beta={beta}'] = row
    print(f"literal, exponent {'1/2' if beta is None else f'1/2-{beta}'}: log10|N| at X=10,100,1e4,1e6:", [f'{v:.3g}' for _, v in row])
print(f"  (prefactor p*k^(p-1) = {p*k**(p-1)}: with exponent -> 0, C(X)^(X^e) -> 1, so |N| -> {p*k**(p-1)}, never below 1)")
# (2) psi(X) from real primes
M = 10**8; s = np.ones(M + 1, bool); s[:2] = False
for i in range(2, int(M**.5) + 1):
    if s[i]: s[i*i::i] = False
ps = np.nonzero(s)[0]; lam = np.zeros(M + 1)
for q in ps: 
    if q > 10**4: break
    t = q*q
    while t <= M: lam[t] += math.log(q); t *= q
lam[ps] += np.log(ps.astype(float)); psi = np.cumsum(lam)
Xs = np.unique(np.logspace(2, 8, 61).astype(int)); g = 14.134725141734693
def pairterm(beta, X):            # 2 Re(X^rho / rho), rho = beta + i g
    r = complex(beta, g); return 2*(X**r/r).real
rows = []
for X in Xs:
    E = (psi[X] - X)/math.sqrt(X)
    E6 = E - (pairterm(0.6, X) - pairterm(0.5, X))/math.sqrt(X)
    E75 = E - (pairterm(0.75, X) - pairterm(0.5, X))/math.sqrt(X)
    rows.append((int(X), E, E6, E75))
out['E'] = rows
for X, E, E6, E75 in rows[::10]:
    print(f"X={X:>10d}: (psi-X)/sqrtX real {E:+.3f} | first zero at beta 0.6: {E6:+.3f} | at 0.75: {E75:+.3f} | X^(b-1/2): {X**0.1:.2f}, {X**0.25:.1f}")
A = np.array(rows)
print("max |E| real", abs(A[:,1]).max(), " max |E| beta .6", abs(A[:,2]).max(), " beta .75", abs(A[:,3]).max())
# undo with line 3's factor
for b, col in ((0.6, 2), (0.75, 3)):
    sc = abs(A[:, col])*A[:, 0]**(0.5 - b); print(f"beta {b}: max |E| * X^(1/2-beta) over last decade {sc[-10:].max():.3f} (bounded => the factor exactly undoes the growth)")
json.dump(out, open('swap.json', 'w'), indent=1)
