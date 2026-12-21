# Is the stall caused by the chaotic barcode's drifting count? Remove the slow drift, keep the local gaps, retry.
import numpy as np, json
from surgery import Ns, setup, corr_grad, surgery, gaps, Z, NB, d
from scipy.ndimage import uniform_filter1d
Ninv_g = np.linspace(1, 3000, 300001); Ng = Ns(Ninv_g); Ninv = lambda s: np.interp(s, Ng, Ninv_g)
res = {}
for k in ['chaos', 'random']:
    t0 = np.array(d['strips'][k]['ruler']); s = Ns(t0); k_ = np.arange(NB) + Ns(Z[0])
    drift = s - k_
    for win in [9, 25]:
        sm = uniform_filter1d(drift, win, mode='nearest')
        t1 = Ninv(s - sm)
        u, Ic = setup(60); r1, _ = corr_grad(t1, u, Ic)
        t, r, dv, path = surgery(t1, 60, target=0.935, maxit=3000)
        g = gaps(t1); gz = gaps(t)
        tot = Ns(t) - Ns(t0)
        print(f'{k} drift removed (window {win}): drift RMS {np.sqrt(np.mean(sm**2)):.2f} gaps; score {r1:.3f} -> {r:.3f} after RMS move {np.sqrt(np.mean(dv**2)):.3f}; '
              f'near {np.mean(g<.25):.1%}->{np.mean(gz<.25):.1%} spread {g.std():.2f}->{gz.std():.2f}; dist to zeros {np.sqrt(np.mean((Ns(t)-Ns(Z[:NB]))**2)):.2f}')
        res[f'{k}_w{win}'] = dict(r1=round(float(r1),3), r=round(float(r),3), rms=round(float(np.sqrt(np.mean(dv**2))),3),
            drift=round(float(np.sqrt(np.mean(sm**2))),3), sd=round(float(gz.std()),3), near=round(float(np.mean(gz<.25)),3))
json.dump(res, open('surgery2.json', 'w'))
