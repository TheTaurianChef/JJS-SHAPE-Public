"""Connes-style auxiliary function on a facet (2026-12-15, Jason Viera Sr.: "Yes" -- the scaling flow as a Frobenius).
Connes-Consani(-Moscovici, van Suijlekom): the GROUND STATE of the Weil form restricted to a window approximates the zeta
zeros (its Fourier transform vanishes near them). That is a Stepanov-type auxiliary function produced by an extremal
principle from the primes alone. Question: does it vanish at MORE zeros than it has degrees of freedom (free
multiplicity), or exactly as many (full price)?
Setup: facet of n bumps (pside.build, primes only, no zeros used), ground state c of Q against G, transform
F(t) = sum_k c_k e^{i t x_k} bhat(t); count window zeros where |F| < 10% of its typical size in the window.
Usage: python3 ground_state.py"""
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..')
from pside import build
from zside import bhat, Z
from design import count_in_window, designed_positions

def ground(x, w, T):
    Q, G = build(x, w, T)
    gv, gV = la.eigh(G); k = gv > 1e-9*gv.max(); S = gV[:, k]/np.sqrt(gv[k])
    ev, eV = la.eigh(S.T @ Q @ S)
    return ev[0], S @ eV[:, 0]

def F(t, x, c, w, T):
    xc = x - x.mean()
    return np.exp(1j*np.outer(t, xc)) @ c * bhat(1j*t, w, T)

out = []
rng = np.random.default_rng(1)
for T in (600.0, 1200.0):
    for w in (0.6, 0.4):
        cnt = count_in_window(T, w)
        win = Z[np.abs(Z - T) < np.pi/w]
        for n in sorted({int(round(cnt))+1, int(round(cnt)), max(2, int(round(cnt))-2), max(2, int(round(0.6*cnt)))}, reverse=True):
            x = designed_positions(n, w, rng)
            lam, c = ground(x, w, T)
            tt = np.linspace(T - np.pi/w, T + np.pi/w, 3001)
            typ = np.sqrt(np.mean(np.abs(F(tt, x, c, w, T))**2))
            at = np.abs(F(win, x, c, w, T))/typ
            killed = int(np.sum(at < 0.1))
            out.append(dict(T=T, w=w, window_zeros=len(win), n=n, room=float(lam), killed=killed, median=float(np.median(at))))
            print(f"T = {T:6.0f}, w = {w}: {len(win)} zeros in window, n = {n:2d} bumps -> ground state vanishes (<10%) at "
                  f"{killed:2d} of them (median {np.median(at):.3f}); room {lam:+.4f}", flush=True)
json.dump(out, open('ground_state.json', 'w'), indent=1)
