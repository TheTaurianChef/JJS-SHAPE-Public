"""Check of the L = 2.4 anomaly in ground_untuned.py (2026-12-15).
Suspect: the Weil form on a symmetric log-window commutes with the reflection u -> -u, so every eigenvector is even or
odd. The zero-localization theorem (Connes-Consani-Moscovici) needs the bottom eigenvector EVEN; an odd ground state has
a purely imaginary transform, and taking the real part after a phase fix at one point reads noise.
Here: split Q into even and odd sectors, report both bottom eigenvalues, take the transform of each sector's ground
state exactly (Re for even, Im for odd, window centred), and match its sign changes to the zeta zeros below 80.
Also sweeps L more finely.  Usage: python3 ground_parity.py"""
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..')
from pside import build
from zside import bhat, Z

zz = Z[Z < 80]
t = np.linspace(0.5, 80, 80000)


def sector_ground(Q, G, P):
    """Bottom generalized eigenpair of (Q, G) restricted to the range of the projector P."""
    pv, pV = la.eigh(P); B = pV[:, pv > 0.5]
    Gs, Qs = B.T @ G @ B, B.T @ Q @ B
    gv, gV = la.eigh(Gs); k = gv > 1e-10 * gv.max(); S = gV[:, k] / np.sqrt(gv[k])
    ev, eV = la.eigh(S.T @ Qs @ S)
    return ev[0], B @ (S @ eV[:, 0])


def match(c, x, w, odd):
    Ft = (np.exp(1j * np.outer(t, x - x.mean())) @ c) * bhat(1j * t, w, 0.0)
    g = Ft.imag if odd else Ft.real
    leak = np.max(np.abs(Ft.real if odd else Ft.imag)) / np.max(np.abs(Ft))
    roots = t[1:][np.sign(g[1:]) != np.sign(g[:-1])]
    d = np.array([np.min(np.abs(roots - z)) if len(roots) else np.inf for z in zz])
    ok = d < 0.15
    first_miss = float(zz[~ok][0]) if (~ok).any() else None
    return int(ok.sum()), first_miss, len(roots), float(leak), [float(v) for v in d]


out = []
w = 0.08
for L in np.round(np.arange(1.6, 3.21, 0.2), 2):
    x = np.arange(0, L - 2 * w + 1e-9, 1.25 * w); n = len(x)
    Q, G = build(x, w, 0.0)
    R = np.eye(n)[::-1]                      # reflection of the (symmetric) bump grid
    sym = np.max(np.abs(R @ Q @ R - Q)) / np.max(np.abs(Q))
    e_even, c_even = sector_ground(Q, G, (np.eye(n) + R) / 2)
    e_odd, c_odd = sector_ground(Q, G, (np.eye(n) - R) / 2)
    me = match(c_even, x, w, False); mo = match(c_odd, x, w, True)
    bottom = 'even' if e_even < e_odd else 'odd'
    print(f"L = {L:.1f} (primes <= {np.exp(L):5.1f}), n = {n:2d}, reflection asym {sym:.1e} | bottom sector: {bottom:4s} | "
          f"even ev {e_even:+.2e}: {me[0]:2d}/{len(zz)} zeros (first miss {me[1]}) | "
          f"odd ev {e_odd:+.2e}: {mo[0]:2d}/{len(zz)} (first miss {mo[1]})", flush=True)
    out.append(dict(L=float(L), n=n, asym=float(sym), bottom=bottom,
                    even=dict(ev=float(e_even), matched=me[0], first_miss=me[1], n_roots=me[2], leak=me[3], dist=me[4]),
                    odd=dict(ev=float(e_odd), matched=mo[0], first_miss=mo[1], n_roots=mo[2], leak=mo[3], dist=mo[4])))
json.dump(out, open('ground_parity.json', 'w'), indent=1)
