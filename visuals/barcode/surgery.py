# Barcode surgery: nudge a barcode's bars until it passes the explicit-formula checksum; measure the move.
import numpy as np, json
from scipy.special import loggamma
d = json.load(open('barcode.json')); Z = np.load('../../data/zeros1500.npy'); NB = d['NB']
def Ns(t):
    return (np.imag(loggamma(0.25 + 0.5j*t)) - 0.5*t*np.log(np.pi))/np.pi + 1
T = Z[NB-1]
def setup(xmax):
    u = np.linspace(np.log(1.5), np.log(xmax), int(3000*np.log(xmax/1.5)/np.log(40)))
    pp = []
    for p in range(2, int(xmax)+1):
        if all(p % q for q in range(2, int(p**.5)+1)):
            q = p
            while q <= xmax: pp.append((q, p)); q *= p
    ideal = sum(np.log(p)/np.sqrt(q)*np.exp(-((u-np.log(q))/0.012)**2) for q, p in pp)
    return u, ideal - ideal.mean()
def corr_grad(t, u, Ic):
    w = np.exp(-(t/(0.55*T))**2); dw = -2*t/(0.55*T)**2*w
    C = np.cos(np.outer(u, t)); S_ = np.sin(np.outer(u, t))
    D = -(C*w).sum(1); Dc = D - D.mean()
    nD, nI = np.linalg.norm(Dc), np.linalg.norm(Ic); r = Dc@Ic/(nD*nI)
    g = Ic/(nD*nI) - r*Dc/nD**2; g = g - g.mean()
    dD = (u[:, None]*S_)*w - C*dw         # dD/dt_i
    return r, g@dD
def gaps(t):
    s = Ns(np.sort(t)); dd = np.diff(s); return dd/dd.mean()
def surgery(t0, xmax, target=0.94, maxit=4000):
    u, Ic = setup(xmax); t = t0.copy(); path = []
    for it in range(maxit):
        r, g = corr_grad(t, u, Ic)
        mv = np.sqrt(np.mean((Ns(t) - Ns(t0))**2))
        if it % 20 == 0: path.append((round(float(mv), 4), round(float(r), 4)))
        if r >= target: break
        loc = 2*np.pi/np.log(t/(2*np.pi))                 # local average gap
        step = g*loc**2; step *= 0.01*loc.mean()/np.abs(step).max()   # max move 1% of a gap per step
        t = t + step
    dv = Ns(t) - Ns(t0)
    path.append((round(float(np.sqrt(np.mean(dv**2))), 4), round(float(r), 4)))
    return t, r, dv, path
def _main():
  pass
if __name__ == "__main__":
    out = {}
    for xmax in [60, 120]:
        u, Ic = setup(xmax)
        r0z, _ = corr_grad(Z[:NB], u, Ic)
        print(f'--- checksum up to x = {xmax}: zeros score {r0z:.3f}')
        for k in ['chaos', 'random', 'guitar']:
            t0 = np.array(d['strips'][k]['ruler'])
            rs, _ = corr_grad(t0, u, Ic)
            t, r, dv, path = surgery(t0, xmax, target=r0z)
            g0, g1 = gaps(t0), gaps(t)
            dz0 = np.sqrt(np.mean((Ns(t0) - Ns(Z[:NB]))**2)); dz1 = np.sqrt(np.mean((Ns(t) - Ns(Z[:NB]))**2))
            print(f'{k:7s} start {rs:+.3f} -> {r:.3f}; moved RMS {np.sqrt(np.mean(dv**2)):.3f} gaps, max {np.abs(dv).max():.3f}, '
                  f'90% of bars under {np.quantile(np.abs(dv), .9):.3f}; near {np.mean(g0<.25):.1%}->{np.mean(g1<.25):.1%}, '
                  f'spread {g0.std():.2f}->{g1.std():.2f}; distance to zeros {dz0:.2f}->{dz1:.2f}')
            out[f'{k}_{xmax}'] = {'start': round(float(rs), 3), 'end': round(float(r), 3), 'rms': round(float(np.sqrt(np.mean(dv**2))), 4),
                'max': round(float(np.abs(dv).max()), 4), 'q90': round(float(np.quantile(np.abs(dv), .9)), 4),
                'near0': round(float(np.mean(g0<.25)), 3), 'near1': round(float(np.mean(g1<.25)), 3),
                'sd0': round(float(g0.std()), 3), 'sd1': round(float(g1.std()), 3), 'dz0': round(float(dz0), 3), 'dz1': round(float(dz1), 3),
                'path': path, 't0': np.round(t0, 4).tolist(), 't': np.round(t, 4).tolist(), 'dv': np.round(dv, 4).tolist()}
    json.dump(out, open('surgery.json', 'w'))
