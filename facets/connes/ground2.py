import numpy as np, scipy.linalg as la, json, math
exec(open('ground.py').read().split("out = {}")[0])
Z10 = zside.Z[:10]
def report(tag, x, w, c, P):
    zz, _ = zeros_of(x, w, c, tmax=52)
    L = 0.5*math.log(P); dens = L/math.pi
    err = np.array([np.min(np.abs(zz - z)) for z in Z10]); chance = 1/(4*dens)
    inwin = zz[(zz > 12) & (zz < 52)]
    print(f"{tag}: {len(inwin)} transform zeros in [12,52] vs zeta's 10 | distance to zeta zeros: median {np.median(err):.4f}, max {err.max():.3f} (chance level ~{chance:.2f})", flush=True)
    return dict(n_in=len(inwin), err=err.tolist(), chance=chance)
out = {}
for P in (53, 97):
    m = 48; x, w, c, ev, Q, G = ground(P, m)
    sym = float(np.linalg.norm(c - c[::-1])/np.linalg.norm(c)), float(np.linalg.norm(c + c[::-1])/np.linalg.norm(c))
    print(f"primes <= {P}: ground state mirror check |c - flip(c)| {sym[0]:.2e}, |c + flip(c)| {sym[1]:.2e}  (already flip-symmetric)")
    out[f'connes_P{P}'] = report(f"  Connes-style plain, primes <= {P}", x, w, c, P)
    ev2, V2 = la.eigh(Q*Q, G*G); out[f'squared_P{P}'] = report(f"  squared form, primes <= {P}      ", x, w, V2[:, 0], P)
    J = np.arange(m)[::-1]; ev3, V3 = la.eigh(Q*Q[np.ix_(J, J)], G*G[np.ix_(J, J)]); out[f'flipsq_P{P}'] = report(f"  flipped square, primes <= {P}    ", x, w, V3[:, 0], P)
json.dump(out, open('ground2.json', 'w'), indent=1)
