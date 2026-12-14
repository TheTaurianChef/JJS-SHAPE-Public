"""All heights at once (agreed test, Jason Viera Sr.). The Hardy-steered four-fin heat sink certifies one height at a
time. Here the push along the moving fins is bounded over the WHOLE window 1100-1400 by one mean-value inequality.

Object. Fins W(T) from Hardy's wave (full Riemann-Siegel, as in hardysteer.py). Gauge-free form: with K = L L^*,
Pi(T) = L^* W W^* L (an orthogonal projector of rank 4) and Y(T) = Pi(T) Phat(T) Pi(T), Phat = L^{-1} P L^{-*}.
Y has the same eigenvalues as the 4x4 push X = W^* P W, so ||X||_op <= ||Y||_F.

Shape (short x long). Phat(T) = sum_f Chat_f e^{i f T} over f = +-log p^k (the long prime sum, 2,888 frequencies).
G_f(T) = Pi(T) Chat_f Pi(T) carries the fins, which are set by the short (~sqrt T) Riemann-Siegel sum. Its Fourier
series over a period L = 340 (smooth taper = 1 on the window) gives Y(T) = sum_{f, s} g_{f,s} e^{i(f + s)T} exactly on
the window: every prime frequency is smeared by the fins' own frequencies s. (This is the linearisation: the fins are
written as a smooth function of height, no assumption on how they depend on the short sum.)

Tool (rigorous, uses only the sizes |g|): Selberg majorant w >= 1 on the window, Fourier support [-D, D], integral
H + 2 pi/D. Then mean_window ||Y||_F^2 <= (1 + 2 pi/(H D)) sum_{|lam_j - lam_k| < D} |g_j| |g_k|.
Cost = bound / room^2 (< 1 is what a proof needs). Same tool on the fixed 4-fin sink for comparison (plain MV: 11.75).
Usage: python3 allheights.py"""
import json, math, sys, numpy as np, scipy.linalg as la
from diet import Facet
from hardysteer import zeros_from_Z, formz, f, Ts, M0, Pf, lmin       # reuses the built sink (runs its table first)

H, L, dt = 300.0, 340.0, 0.05
Tg = 1080 + np.arange(int(L/dt))*dt                                   # one period of the extended window
inwin = (Tg >= 1100) & (Tg <= 1400)
def taper(t):
    s = lambda u: np.where(u > 0, np.exp(-1/np.maximum(u, 1e-300)), 0.0)
    a = np.clip((t - 1080)/20, 0, 1); b = np.clip((1420 - t)/20, 0, 1)
    r = lambda u: s(u)/(s(u) + s(1 - u)); return r(a)*r(b)
tau = taper(Tg)
Lc = la.cholesky(f.K, lower=True); Li = la.inv(Lc)
WT = f.WT[:, None, None]; An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0)
Cp = -WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2; Cm = -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2
C = np.concatenate([Cp, Cm]); fr = np.concatenate([f.LN, -f.LN])
Ch = Li @ C @ Li.conj().T                                             # Chat_f
print(f"\nAll heights at once: window {1100}-{1400} (H = {H:.0f}), {len(fr)} prime frequencies, grid step {dt}", flush=True)

gz = zeros_from_Z(1035, 1465)                                          # full Riemann-Siegel zeros
def proj(W): V = Lc.conj().T @ W; return V @ V.conj().T
Pi_h = np.array([proj(la.eigh(formz(T, gz), f.K)[1][:, :4]) for T in Tg])
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0.values()]                   # fixed 4-fin sink (heatsink.py)
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K)
Wfix = V[:, np.argsort(w)[::-1]][:, :4]; Pi_f = proj(Wfix)

def room_of(Wfun): return min(lmin(Wfun(T).conj().T @ (M0[T] - Pf[T]) @ Wfun(T)) for T in Ts)
room_h = room_of(lambda T: la.eigh(formz(T, gz), f.K)[1][:, :4]); room_f = room_of(lambda T: Wfix)

def truth(Pi):
    Tt = Tg[inwin][::4]; E = np.exp(1j*np.outer(Tt, fr)); Ph = np.einsum('tn,nij->tij', E, Ch)
    P_ = Pi[inwin][::4] if Pi.ndim == 3 else Pi[None]; Y = P_ @ Ph @ P_; Y = (Y + np.conj(np.swapaxes(Y, 1, 2)))/2
    ev = np.linalg.eigvalsh(Y); return np.mean(np.max(ev**2, 1)), np.mean(np.sum(ev**2, 1))

def coeffs_moving(Pi):
    """|g_{f,s}| for all prime frequencies f and fin frequencies s (FFT of tau * Pi Chat_f Pi over the period)."""
    n = len(Tg); s = 2*np.pi*np.fft.fftfreq(n, d=dt); lam, amp = [], []
    for c0 in range(0, len(fr), 64):
        G = np.einsum('tij,njk,tkl->ntil', Pi, Ch[c0:c0+64], Pi, optimize=True)*tau[None, :, None, None]
        # Y(T) = sum_f e^{ifT} G_f(T); FFT on grid starting at Tg[0] -> coefficient of e^{i s T}
        g = np.fft.fft(G, axis=1)/n*np.exp(-1j*s[None, :, None, None]*Tg[0])
        lam.append((fr[c0:c0+64, None] + s[None, :]).ravel()); amp.append(np.sqrt(np.sum(np.abs(g)**2, axis=(2, 3))).ravel())
    return np.concatenate(lam), np.concatenate(amp), s

def selberg(lam, amp, Ds):
    o = np.argsort(lam); l, a = lam[o], amp[o]; cs = np.concatenate([[0], np.cumsum(a)]); out = {}
    for D in Ds:
        lo = np.searchsorted(l, l - D, 'right'); hi = np.searchsorted(l, l + D, 'left')
        S = np.sum(a*(cs[hi] - cs[lo])); out[D] = (1 + 2*np.pi/(H*D))*S
    return out

Ds = [2*np.pi/H*k for k in (0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4)]
amp_f = np.sqrt(np.sum(np.abs(Pi_f @ Ch @ Pi_f)**2, axis=(1, 2)))
bf = selberg(fr, amp_f, Ds); tf = truth(Pi_f)
print(f"fixed 4 fins: room {room_f:.4g} | truth: worst-direction {tf[0]/room_f**2:.3f}, entry-by-entry {tf[1]/room_f**2:.3f}")
print("  provable (Selberg) for D x H/2pi = " + ", ".join(f"{D*H/2/np.pi:g}: {bf[D]/room_f**2:.2f}" for D in Ds), flush=True)

lam, amp, s = coeffs_moving(Pi_h); th = truth(Pi_h)

fin_energy = np.sum(np.sum(np.abs(np.fft.fft(Pi_h*tau[:, None, None], axis=0))**2, axis=(1, 2)).reshape(-1, 1), axis=1)
order = np.argsort(np.abs(s)); cum = np.cumsum(fin_energy[order])/fin_energy.sum()
bw = {q: np.abs(s[order][np.searchsorted(cum, q)]) for q in (0.9, 0.99, 0.999)}
print(f"Hardy-steered 4 fins: room {room_h:.4g} | truth: worst-direction {th[0]/room_h**2:.3f}, entry-by-entry {th[1]/room_h**2:.3f}")
print(f"  fins' own frequencies: 90% / 99% / 99.9% of their energy below {bw[0.9]:.2f} / {bw[0.99]:.2f} / {bw[0.999]:.2f}"
      f" (prime frequencies are spaced as little as {np.min(np.diff(np.sort(fr))):.1e})")
bh = selberg(lam, amp, Ds)
print("  provable (Selberg) for D x H/2pi = " + ", ".join(f"{D*H/2/np.pi:g}: {bh[D]/room_h**2:.2f}" for D in Ds), flush=True)
best = min(bh.values())/room_h**2; json.dump({'room_fixed': room_f, 'room_hardy': room_h, 'truth_fixed': [x/room_f**2 for x in tf],
    'truth_hardy': [x/room_h**2 for x in th], 'provable_fixed': {f'{D*H/2/np.pi:g}': v/room_f**2 for D, v in bf.items()},
    'provable_hardy': {f'{D*H/2/np.pi:g}': v/room_h**2 for D, v in bh.items()}, 'bandwidth': {str(k): float(v) for k, v in bw.items()}},
    open('allheights.json', 'w'), indent=1)
print(f"best provable cost for the Hardy-steered sink over all heights in the window: {best:.2f} (needs < 1)")
