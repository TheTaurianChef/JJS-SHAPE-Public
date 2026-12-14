"""The barbershop pole (Jason Viera Sr.). A barber pole's stripes spiral: the pattern turns at a steady rate and repeats
with a fixed pitch as you go up. Question: does the perfect (prime-steered = tracking) heat sink move like that, repeating
with the average spacing of the zeros? If so, a steady helix (a pattern that depends on the height only, through fixed
frequencies) could replace the steering, and fixed frequencies are what the mean-value bound can handle.
1) repeat test: overlap of the tracking block at heights T and T + tau, averaged over T, vs tau;
2) barber-pole sink: fold the tracking block over one pitch p (phase = (T - T0)/p mod 1), average per phase, use it for
   all heights; measure match, true cost, hearing. Usage: python3 barberpole.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); tile = np.asarray(st['tiles'][st['history'][-1][0]])
f = Facet(tile); dt = 0.1; Tg = np.arange(1100, 1400, dt)
blk = np.array([la.eigh(f.form(T), f.K)[1][:, :4] for T in Tg]); Kh = f.K
proj = np.einsum('tia,tja->tij', blk, blk.conj())                       # projector onto the block (K-sense: W W*)
ov = lambda A, B: np.real(np.einsum('ij,jk,kl,li->', A, Kh, B, Kh))/4
sp = 2*math.pi/math.log(1250/(2*math.pi)); print(f"average zero spacing near 1250: {sp:.3f}")
print("repeat test (1 = same block, ~0.5 = unrelated):")
for tau in (0.3, 0.6, sp/2, sp, 1.5*sp, 2*sp, 3*sp, 5*sp, 10*sp):
    k = int(round(tau/dt)); print(f"  tau {tau:6.2f}: overlap {np.mean([ov(proj[i], proj[i+k]) for i in range(0, len(Tg)-k, 3)]):.3f}")
Ts = np.linspace(1100, 1400, 120); Th = Ts[::4]; Tf = np.linspace(1100, 1400, 1500)
M0 = {T: f.form(T) for T in Ts}; Pf = {T: f.P(T) for T in np.concatenate([Ts, Tf])}
Hd = {d: {T: f.form(T, d) for T in Th} for d in (0.05, 0.1, 0.2)}
lmin = lambda X: np.linalg.eigvalsh((X + X.conj().T)/2)[0]
for p in (sp*0.9, sp, sp*1.1, 2*sp):
    nb = 24; ph = ((Tg - 1100)/p) % 1; Wph = []
    for b in range(nb):
        m = (ph >= b/nb) & (ph < (b + 1)/nb); A = Kh @ proj[m].mean(0) @ Kh; ww, vv = la.eigh((A + A.conj().T)/2, Kh); Wph.append(vv[:, -4:])
    Wof = lambda T: Wph[int(((T - 1100)/p) % 1*nb) % nb]
    room = min(lmin(Wof(T).conj().T @ (M0[T] - Pf[T]) @ Wof(T)) for T in Ts)
    cost = np.mean([np.max(np.linalg.eigvalsh(Wof(T).conj().T @ Pf[T] @ Wof(T))**2) for T in Tf])/room**2 if room > 0 else float('inf')
    hear = {d: np.mean([lmin(Wof(T).conj().T @ Hd[d][T] @ Wof(T)) < 0 for T in Th]) for d in Hd}
    match = np.mean([ov(proj[int(round((T-1100)/dt))-1 if T >= 1400 else int(round((T-1100)/dt))], Wof(T) @ Wof(T).conj().T) for T in Ts])
    print(f"  barber pole, pitch {p:.3f}: match {match:.3f} | true cost {cost:.3f} | hears d=0.05/0.1/0.2: " + "/".join(f"{hear[d]:.0%}" for d in hear), flush=True)
