"""Connes-Consani-Moscovici setting (untuned window, T = 0): ground state of the prime-side Weil form on test functions
supported in a log-window of length L (bumps of half-width w), and the real zeros of its Fourier transform, compared
with the zeta zeros. Degrees of freedom: n real coefficients.  Usage: python3 ground_untuned.py"""
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..')
from pside import build
from zside import bhat, Z
out = []
for L, w in ((1.6, 0.08), (2.4, 0.08), (3.2, 0.08)):
    x = np.arange(0, L - 2*w + 1e-9, 1.25*w); n = len(x)
    Q, G = build(x, w, 0.0)
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); S = gV[:, k]/np.sqrt(gv[k])
    ev, eV = la.eigh(S.T @ Q @ S); c = S @ eV[:, 0]
    t = np.linspace(0.5, 80, 40000)
    Ft = (np.exp(1j*np.outer(t, x - x.mean())) @ c) * bhat(1j*t, w, 0.0)
    # transform of an even-in-log function is real up to the centring phase; use the real part after removing the phase
    ph = np.angle(np.sum(Ft*np.conj(Ft[0]))) if False else 0
    g = np.real(Ft * np.exp(-1j*np.angle(Ft[np.argmax(np.abs(Ft))])))
    roots = t[1:][np.sign(g[1:]) != np.sign(g[:-1])]
    zz = Z[Z < 80]
    matched = [z for z in zz if np.min(np.abs(roots - z)) < 0.15] if len(roots) else []
    first_miss = next((z for z in zz if not (len(roots) and np.min(np.abs(roots - z)) < 0.15)), None)
    print(f"L = {L} (primes up to {np.exp(L):.1f}), n = {n} coefficients, lowest eigenvalue {ev[0]:+.2e}: "
          f"{len(matched)} of {len(zz)} zeta zeros below 80 matched within 0.15; first miss at {first_miss}", flush=True)
    out.append(dict(L=L, n=n, ev0=float(ev[0]), matched=len(matched), matched_list=[float(m) for m in matched],
                    first_miss=None if first_miss is None else float(first_miss)))
json.dump(out, open('ground_untuned.json', 'w'), indent=1)
