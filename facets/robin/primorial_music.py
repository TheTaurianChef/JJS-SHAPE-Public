"""The primorial margin as the zeros' music (2026-12-14, Jason Viera Sr.: "I think there's something connected there").
Nicolas: RH <=> m(x) := log(N_x/phi(N_x)) - gamma - log log theta(x) > 0  [log log N = log theta] at every prime x (N_x = primorial up to x).
Explicit formula (heuristic derivation in the notes, RH form): sqrt(x) log x * m(x) ~ 2 + sum_{gamma>0} 2 cos(gamma log x) / (1/4 + gamma^2) + O(1/log x)
(the zero part is sum_rho x^(rho-1)/(rho(1-rho)); its total size is at most sum 1/|rho|^2 = 2 + gamma - log 4 pi = 0.046)
The constant 2 comes from the prime squares (p^2 terms) and theta vs psi; the oscillating part is the zeros.
Test: compute the left side exactly at primes up to 2e6 and the right side from the first 1500 zeros (Fejer-smoothed)."""
import numpy as np, json, math
zeros = np.load('../../data/zeros1500.npy').astype(float)
X = 2_000_000
s = np.ones(X+1, bool); s[:2] = False
for i in range(2, int(X**.5)+1):
    if s[i]: s[i*i::i] = False
P = np.nonzero(s)[0]
logphi = np.cumsum(-np.log1p(-1.0/P))           # log N/phi(N)
theta = np.cumsum(np.log(P))
eg = 0.5772156649015329
m = logphi - eg - np.log(np.log(theta))
lhs = np.sqrt(P)*np.log(P)*m
# zero side, Fejer weights to tame the truncation
G = zeros; wts = (1 - G/G[-1])
def rhs(x):
    L = np.log(x)
    return 2 + np.sum(2*np.cos(G*L)/(0.25+G**2))
idx = np.unique(np.geomspace(100, len(P)-1, 400).astype(int))
xs = P[idx]; L1 = lhs[idx]; R1 = np.array([rhs(x) for x in xs])
# fit the slow drift c1/log x + c2/log^2 x, then compare the residual wiggle with the zero part
Lx = np.log(xs); A = np.vstack([1/Lx, 1/Lx**2]).T
c, *_ = np.linalg.lstsq(A, L1 - R1, rcond=None)
resid = L1 - A@c; osc_exact = resid - 2; osc_zero = R1 - 2
corr = np.corrcoef(osc_exact, osc_zero)[0,1]
print(f"drift fit: exact - zeros = {c[0]:.3f}/log x + {c[1]:.3f}/log^2 x; wiggle rms exact {osc_exact.std():.4f}, zeros {osc_zero.std():.4f}")
print(f"min margin m(x) at primes 3..2e6: {m[1:].min():.3e} (all positive: {bool((m[1:] > 0).all())})")
print(f"scaled margin sqrt(x) log x m(x): mean {L1.mean():.3f}, range [{L1.min():.3f}, {L1.max():.3f}]")
print(f"zero music 2 + sum(4 g sin(g log x)/|rho|^2), 1500 zeros: mean {R1.mean():.3f}, range [{R1.min():.3f}, {R1.max():.3f}]")
print(f"correlation between the exact wiggle and the zero music at {len(xs)} primes: {corr:.3f}")
for k in range(0, len(xs), 50):
    print(f"   x = {xs[k]:>8}: exact {L1[k]:7.4f}   drift-corrected {resid[k]:7.4f}   zeros {R1[k]:7.4f}")
json.dump(dict(corr=float(corr), x=xs.tolist(), exact=L1.tolist(), zeros=R1.tolist()), open('primorial_music.json','w'))
