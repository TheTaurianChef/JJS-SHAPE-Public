"""Let the tile grow (Jason Viera Sr.: "let it grow, replicate it over the height, then subtract the difference from the
target"). Reading used: (1) grow: scale the best tile's positions by s = log(T/2pi)/log(1250/2pi), so it keeps its shape
relative to the zero spacing (which shrinks like 2pi/log(T/2pi)); (2) replicate: rebuild the facet and its four fins at each
height (four weakest directions averaged over the heights there), window length H = T (fits in [T, 2T]); (3) subtract the
difference from the target: report the shortfall against the target (provable cost < 1 AND hearing a zero 0.2 off).
Zeros from Hardy's wave. Usage: python3 growtile.py"""
import json, math, numpy as np, scipy.linalg as la
import diet
from diet import Facet
from hardysteer import zeros_from_Z
st = json.load(open('nine_state.json')); tile0 = np.asarray(st['tiles'][st['history'][-1][0]])
lmin = lambda W, M: np.linalg.eigvalsh(W.conj().T @ M @ W)[0]
def run(T0, s, H, rng):
    f = Facet(s*tile0); gz = zeros_from_Z(T0 - 45, T0 + 345); diet.gam_all = gz
    Ts = np.sort(rng.uniform(T0, T0 + 300, 40)); F = [f.form(T) for T in Ts]
    vs = [la.eigh(M, f.K)[1][:, 0] for M in F]
    Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K)
    W = V[:, np.argsort(w)[::-1]][:, :4]
    room = min(lmin(W, M - f.P(T)) for M, T in zip(F, Ts))
    An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]; c2 = []
    for a, b, wt in ((An, Bn, WT), (Bn, An, WT)):
        C = -wt*(a + np.conj(np.swapaxes(b, 1, 2)))/2; c2.append(np.sum(np.abs(np.einsum('ki,nkl,lj->nij', W.conj(), C, W))**2, axis=(1, 2)))
    c2 = np.concatenate(c2); fr = np.concatenate([f.LN, -f.LN]); o = np.argsort(fr); d = np.full(len(fr), np.inf); g = np.diff(fr[o])
    d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g); dd = np.empty(len(fr)); dd[o] = d
    cost = np.sum(c2*(1 + 3*math.pi/(H*dd)))/room**2
    hear = {dl: float(np.mean([lmin(W, f.form(T, dl)) < 0 for T in Ts])) for dl in (0.1, 0.2, 0.3)}
    return dict(T=T0, scale=s, span=float(s*(tile0.max() - tile0.min())), primes=int(len(f.LN)), room=room, cost=cost, hears=hear,
                short_cost=max(0.0, cost - 1), short_hear02=max(0.0, 0.9 - hear[0.2]))
rng = np.random.default_rng(3); out = []
base = math.log(1250/(2*math.pi))
print("target: provable cost < 1 and hears a zero 0.2 off at >= 90% of heights")
for T0, grow in ((1100, False), (30000, False), (30000, True), (100000, True), (300000, True)):
    s = math.log(T0/(2*math.pi))/base if grow else 1.0; H = 30000.0 if T0 < 30000 else float(T0)
    r = run(T0, s, H, rng); r['grow'] = grow; out.append(r)
    print(f"  T={T0:>6} {'grown' if grow else 'fixed'} tile x{s:.2f} (span {r['span']:.2f}, {r['primes']} prime powers), window {H:.0f}: "
          f"room {r['room']:.2f}, provable {r['cost']:.2f} | hears 0.1/0.2/0.3: " + "/".join(f"{v:.0%}" for v in r['hears'].values())
          + f" | short of target: cost {r['short_cost']:.2f}, hearing {r['short_hear02']:.0%}", flush=True)
json.dump(out, open('growtile.json', 'w'), indent=1)
