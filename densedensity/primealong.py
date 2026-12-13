"""The prime side along the closed-form weak direction v(T) (polynomial with roots at the n-1 nearest zeros).

Along v: pressure pi_v = v*Pi'v / v*Kv, prime part p_v = v*P'v / v*Kv, room_v = pi_v + p_v.
Reports the cancellation (how precisely the prime part must match the pressure), what happens if the prime sum is cut
at n <= e^{theta * reach} (fewer primes), and how fast p_v moves with T compared with a Dirichlet polynomial.
Usage: python3 primealong.py T_lo T_hi spacing [heights]"""
import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside
Tlo, Thi, sp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); NH = int(sys.argv[4]) if len(sys.argv) > 4 else 300
gam_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
E = lambda a: np.where(np.abs(a) < 1e-12, 2.0, 2*np.sinh(a)/np.where(np.abs(a) < 1e-12, 1, a))
Hc = lambda z, T: 0.5*E(z + 1j*T) + 0.25*E(z + 1j*T + 1j*np.pi) + 0.25*E(z + 1j*T - 1j*np.pi)
n = 2
while (n - 1)*sp + 2 < 1.10*math.log(Tlo): n += 1
x = sp*np.arange(n); reach = (n - 1)*sp + 2; D = x[:, None] - x[None, :]; K0 = kap(D)
LN, WT = pside.primepowers(math.exp(reach) + 3); m = LN < reach; LN, WT = LN[m].copy(), WT[m].copy()
A = kap(LN[None, None, :] - D[:, :, None]); B = kap(-LN[None, None, :] - D[:, :, None])
def zero_side(T):
    gam = gam_all[np.abs(gam_all - T) < 40]; zs = np.concatenate([1j*gam, -1j*gam])
    a = np.exp(zs[None, :]*x[:, None])*Hc(zs, T)[None, :]; M = a @ a.conj().T; U = np.exp(-1j*T*x)
    return (np.conj(U)[:, None]*M*U[None, :] + (np.conj(U)[:, None]*M*U[None, :]).conj().T)/2, gam
def vdir(T, gam):
    y = T - gam; zeta = np.exp(1j*y*sp); idx = np.argsort(np.abs(y))[:n-1]
    return np.conj(np.poly(zeta[idx])[::-1])
def terms(v, T):   # per-prime-power contributions to v*P'v (real part), length len(LN)
    al = np.einsum('k,kln,l->n', np.conj(v), A, v); be = np.einsum('k,kln,l->n', np.conj(v), B, v)
    return -(WT*(np.exp(1j*T*LN)*al + np.exp(-1j*T*LN)*be)).real
thetas = (0.5, 0.75, 0.9, 1.0); Ts = np.linspace(Tlo, Thi, NH); rows = []
for T in Ts:
    M, gam = zero_side(T); v = vdir(T, gam); nv = (np.conj(v) @ K0 @ v).real
    tm = terms(v, T); p = tm.sum()/nv; pi = (np.conj(v) @ M @ v).real/nv - p
    cut = [pi + tm[LN <= th*reach].sum()/nv for th in thetas]
    rows.append((pi, p, pi + p, *cut))
R = np.array(rows); pi, p, room = R[:, 0], R[:, 1], R[:, 2]
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, n = {n} bumps, reach {reach:.2f}, primes up to {math.exp(reach):.0f}")
print(f"  along v(T): pressure median {np.median(pi):.3f}; prime part median {np.median(p):.3f}; room median {np.median(room):.2e} (min {room.min():.2e})")
print(f"  cancellation: room / pressure median {np.median(room/pi):.2e}  -> the prime sum must be right to about 1 part in {1/np.median(room/pi):.0f}")
for j, th in enumerate(thetas):
    r = R[:, 3 + j]; print(f"  primes only up to e^({th:.2f} reach) = {math.exp(th*reach):8.0f}: room along v median {np.median(r):+.3f}, negative at {np.mean(r < 0):.2f} of heights")
dp = np.abs(np.diff(p))/np.diff(Ts); print(f"  speed of the prime part along v(T): median |dp/dT| {np.median(dp):.2f}; for comparison pressure moves {np.median(np.abs(np.diff(pi))/np.diff(Ts)):.2f}")
