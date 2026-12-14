"""Accelerated scaler, more heights: product of sums at the ceiling (gap 0.3) at 100,000 and 1,000,000, plus a check that
the room and hearing hold at the TOP of the window [T, 2T] (fins and tile fixed from the bottom). Usage: python3 accelgrow2.py"""
import json, math, numpy as np, scipy.linalg as la
import diet
from diet import Facet
from hardysteer import zeros_from_Z
from accelgrow import tile0, span0, merge, lmin
import accelgrow as A
out = []; rng = np.random.default_rng(4)
for T0 in (100000, 1000000):
    s_cap = (math.log(T0) - 2)/span0; tile = merge((tile0[:, None] + tile0[None, :]).ravel()*s_cap/2, 0.3)
    diet.gam_all = zeros_from_Z(T0 - 45, T0 + 345); Ts = np.sort(rng.uniform(T0, T0 + 300, 40))
    r = A.run(tile, T0, Ts, None); r.update(T=T0, where='bottom'); out.append(r)
    print(f"height {T0}, product of sums at ceiling x{s_cap:.2f}: {r['bumps']} bumps, {r['primes']} prime powers | room {r['room']:.2f} | "
          f"provable {r['cost_T']:.2f} (unlimited {r['cost_inf']:.2f}) | hears 0.1/0.2/0.3: " + "/".join(f"{v:.0%}" for v in r['hears'].values()), flush=True)
    # same tile and fins, top of the window
    f = Facet(tile); F = [f.form(T) for T in Ts]; Kr = f.K + 1e-10*np.eye(len(tile)); vs = [la.eigh(M, Kr)[1][:, 0] for M in F]
    Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, Kr); W = V[:, np.argsort(w)[::-1]][:, :4]
    T1 = 2*T0 - 300; diet.gam_all = zeros_from_Z(T1 - 45, T1 + 345); T2 = np.sort(rng.uniform(T1, T1 + 300, 40))
    room2 = min(lmin(W, f.form(T) - f.P(T)) for T in T2); h = {dl: float(np.mean([lmin(W, f.form(T, dl)) < 0 for T in T2])) for dl in (0.1, 0.2, 0.3)}
    out.append(dict(T=T1, where='top', room=room2, hears=h))
    print(f"   same tile + fins at the top of the window ({T1}): room {room2:.2f} | hears 0.1/0.2/0.3: " + "/".join(f"{v:.0%}" for v in h.values()), flush=True)
json.dump(out, open('accelgrow2.json', 'w'), indent=1)
