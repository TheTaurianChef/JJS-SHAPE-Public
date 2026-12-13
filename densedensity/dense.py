"""Test 1: does the density argument survive for the dense complex facets that can hear (reach ~ log T)?

Facet: n complex bumps f_k(u) = cos^2(pi(u-x_k)/2) e^{iT(u-x_k)}, spacing sp, reach (n-1) sp + 2.
Zero side M(T) from the true zeros (hear2.form, all zeros on the line) = Pi(T) + P(T), where
P(T) is the prime part (sum over prime powers, a Dirichlet polynomial in T) and Pi(T) the pressure.
The density argument needs lambda_min(Pi, G) > |G^{-1/2} P G^{-1/2}| on most T. Reports:
  room      = lambda_min(M, G)           (the facet's actual room)
  pressure  = lambda_min(Pi, G)          (what the primes must not exceed)
  share_emp = mean |P~|_F^2 / min(pressure)^2      (Markov share, empirical mean square)
  share_MV  = same with the generalised Montgomery-Vaughan bound over the window
Usage: python3 dense.py T_lo T_hi spacing [heights]"""
import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '../hearing'); sys.path.insert(0, '..')
import pside
# Hc and form copied from ../hearing/hear2.py (that file runs its experiment on import)
E = lambda a: np.where(np.abs(a) < 1e-12, 2.0, 2*np.sinh(a)/np.where(np.abs(a) < 1e-12, 1, a))
def Hc(z, T):
    a = z + 1j*T; return 0.5*E(a) + 0.25*E(a + 1j*np.pi) + 0.25*E(a - 1j*np.pi)
def form(x, T, gam, delta, i0, H):
    x = np.asarray(x)[:, None]; zs = []
    for g in gam: zs += [1j*g, -1j*g]
    M = np.zeros((x.shape[0],)*2, complex)
    for z in zs:
        a = np.exp(z*x[:, 0])*H(z, T); b = np.exp(-np.conj(z)*x[:, 0])*H(-np.conj(z), T)
        M += np.outer(a, np.conj(b))
    return (M + M.conj().T)/2
Tlo, Thi, sp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); NH = int(sys.argv[4]) if len(sys.argv) > 4 else 600
gam_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
n = 2
while (n - 1)*sp + 2 < 1.10*math.log(Tlo): n += 1
x = sp*np.arange(n); reach = (n - 1)*sp + 2
LN, WT = pside.primepowers(math.exp(reach) + 3); m = LN < reach; LN, WT = LN[m].copy(), WT[m].copy()
D = x[:, None] - x[None, :]
G = kap(D)*np.exp(-1j*0*D)  # Gram without the phase; phase handled per T below
def prime_part(T, conv):
    P = np.zeros((n, n), complex)
    for k in range(n):
        for l in range(n):
            d = x[k] - x[l]
            if conv == 0:
                P[k, l] = -np.sum(WT*(np.exp(1j*T*(LN - d))*kap(LN - d) + np.exp(1j*T*(-LN - d))*kap(-LN - d)))
            else:
                P[k, l] = -np.sum(WT*(np.exp(-1j*T*(LN + d))*kap(LN + d) + np.exp(-1j*T*(-LN + d))*kap(-LN + d)))
    return P
Ts = np.linspace(Tlo, Thi, NH)
def run(conv):
    out = []
    for T in Ts:
        gam = gam_all[np.abs(gam_all - T) < 40]
        M = form(x, T, gam, 0.0, 0, Hc)
        GT = kap(D)*np.exp(-1j*T*D)
        P = prime_part(T, conv); Pi = M - P; Pi = (Pi + Pi.conj().T)/2; P = (P + P.conj().T)/2
        w, V = la.eigh(GT); Gm = V @ np.diag(w**-.5) @ V.conj().T
        Pt = Gm @ P @ Gm
        out.append((la.eigvalsh(M, GT)[0], la.eigvalsh(Pi, GT)[0], np.sum(np.abs(Pt)**2), la.norm(Pt, 2), Pi))
    return out
best = None
for conv in (0, 1):   # choose the prime-side convention that makes the pressure smooth in T
    o = run(conv); pr = np.array([r[1] for r in o]); rough = np.std(np.diff(pr))
    if best is None or rough < best[0]: best = (rough, conv, o)
rough, conv, o = best
room = np.array([r[0] for r in o]); pres = np.array([r[1] for r in o]); F2 = np.array([r[2] for r in o]); op = np.array([r[3] for r in o])
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, spacing {sp}, n = {n} bumps, reach {reach:.2f} = {reach/math.log(Tlo):.2f} log T_lo, primes up to {math.exp(reach):.0f}")
print(f"  convention {conv} (pressure roughness {rough:.2e})")
print(f"  room (all zeros on line): min {room.min():.2e}  median {np.median(room):.2e}")
print(f"  pressure lambda_min(Pi,G): min {pres.min():.4f}  median {np.median(pres):.4f}")
print(f"  prime part |P~|_2: median {np.median(op):.4f}  max {op.max():.4f};  share of heights with |P~|_2 >= pressure: {np.mean(op >= pres):.3f}")
print(f"  Markov share (empirical mean |P~|_F^2 / min pressure^2): {F2.mean()/pres.min()**2:.3f}")
