"""Closed form for the weak direction of the dense hearing facet.

Dephased basis, zeros on the line: M = sum_gamma w(gamma) w(gamma)^*, with
  w_k(gamma) = H(T - gamma) zeta^k,  zeta = e^{i (T - gamma) sp},  H(y) = transform of the cos^2 bump at y.
So each zero contributes a Vandermonde row. The vector orthogonal to n-1 of them is the coefficient list of
  q(y) = prod_{j=1}^{n-1} (y - zeta_j)       (v_k = conj(coefficient of y^k), so w(gamma)^* v = conj(H q(zeta)))
and the room along it is the sum over the remaining zeros:  sum |H(T-gamma)|^2 |q(zeta)|^2 / (v^* K v).
Tests the closed form against the true weakest direction and room, choosing the n-1 zeros
(a) nearest to T, (b) largest weight |H|.
Usage: python3 closedform.py T_lo T_hi spacing [heights]"""
import sys, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); NH = int(sys.argv[4]) if len(sys.argv) > 4 else 300
gam_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
E = lambda a: np.where(np.abs(a) < 1e-12, 2.0, 2*np.sinh(a)/np.where(np.abs(a) < 1e-12, 1, a))
Hc = lambda z, T: 0.5*E(z + 1j*T) + 0.25*E(z + 1j*T + 1j*np.pi) + 0.25*E(z + 1j*T - 1j*np.pi)
n = 2
while (n - 1)*sp + 2 < 1.10*math.log(Tlo): n += 1
x = sp*np.arange(n); K0 = kap(x[:, None] - x[None, :])
def full(T):
    gam = gam_all[np.abs(gam_all - T) < 40]; zs = np.concatenate([1j*gam, -1j*gam])
    a = np.exp(zs[None, :]*x[:, None])*Hc(zs, T)[None, :]; M = a @ a.conj().T; U = np.exp(-1j*T*x)
    M = np.conj(U)[:, None]*M*U[None, :]; return (M + M.conj().T)/2, gam
ov = lambda u, v: abs(np.conj(u) @ K0 @ v)/math.sqrt((np.conj(u) @ K0 @ u).real*(np.conj(v) @ K0 @ v).real)
def closed(T, gam, pick):
    y = T - gam; Hw = np.abs(Hc(-1j*gam, T)); zeta = np.exp(1j*y*sp)
    idx = np.argsort(np.abs(y))[:n-1] if pick == 'near' else np.argsort(-Hw)[:n-1]
    c = np.poly(zeta[idx])[::-1]          # coefficients of q, lowest degree first
    v = np.conj(c); rest = np.setdiff1d(np.arange(len(gam)), idx)
    q = np.polyval(c[::-1], zeta[rest])
    room = np.sum(Hw[rest]**2*np.abs(q)**2)/(np.conj(v) @ K0 @ v).real
    return v, room
Ts = np.linspace(Tlo, Thi, NH); out = {'near': [], 'weight': []}; rooms = []
for T in Ts:
    M, gam = full(T); w, V = la.eigh(M, K0); vt = V[:, 0]; rooms.append(w[0])
    for pick in out:
        v, r = closed(T, gam, pick); out[pick].append((ov(v, vt), r/w[0]))
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, n = {n} bumps, spacing {sp}; true room median {np.median(rooms):.2e}")
for pick, lab in (('near', 'n-1 nearest zeros'), ('weight', 'n-1 heaviest zeros')):
    a = np.array(out[pick])
    print(f"  {lab:20s}: overlap with true direction median {np.median(a[:,0]):.4f}, 10th pct {np.percentile(a[:,0],10):.4f}, share >= 0.99: {np.mean(a[:,0] >= .99):.2f};"
          f"  closed-form room / true room median {np.median(a[:,1]):.3f} (10th-90th {np.percentile(a[:,1],10):.2f}-{np.percentile(a[:,1],90):.2f})")
