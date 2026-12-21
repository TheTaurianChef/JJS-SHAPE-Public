import numpy as np, json
from scipy.special import loggamma
Z = np.load('../../data/zeros1500.npy')
def Ns(t): return (np.imag(loggamma(0.25 + 0.5j*t)) - 0.5*t*np.log(np.pi))/np.pi + 1
rng = np.random.default_rng(21)
taus = np.linspace(0.02, 2.0, 100)
def K(x):
    x = x - x.mean(); n = len(x)
    S = np.exp(2j*np.pi*np.outer(taus, x)).sum(1); return np.abs(S)**2/n
def smooth(k, w=5): return np.convolve(k, np.ones(w)/w, mode='same')
def unfold_ens(e, n):
    # unfold a GUE/GOE spectrum by its own semicircle, keep the middle n
    R = np.max(np.abs(e)); c = np.clip(e/R, -1, 1); M = len(e)
    s = M*(0.5 + (c*np.sqrt(1-c**2) + np.arcsin(c))/np.pi); m = M//2; return s[m-n//2:m-n//2+n]
def ens(beta, n=1500, M=3000, reps=8):
    ks = []
    for _ in range(reps):
        if beta == 2: A = (rng.normal(size=(M, M)) + 1j*rng.normal(size=(M, M)))/2
        else: A = rng.normal(size=(M, M))
        e = np.linalg.eigvalsh((A + A.conj().T)/2); ks.append(K(unfold_ens(e, n)))
    return np.mean(ks, 0)
kz = K(Ns(Z)); kgue = ens(2, reps=4); kgoe = ens(1, reps=4)
th_gue = np.minimum(taus, 1); th_goe = np.where(taus < 1, 2*taus - taus*np.log(1+2*taus), 2 - taus*np.log((2*taus+1)/(2*taus-1)))
m = taus < 0.8
def slope(k): return float(np.polyfit(taus[m], k[m], 1)[0])
# zeta: average of K over windows (form factor is noisy) -- split zeros in 3 blocks of 500 and average
kz3 = np.mean([K(Ns(Z[i*500:(i+1)*500])) for i in range(3)], 0)
print('slope of K(tau), tau<0.8: zeros(1500)', round(slope(smooth(kz)), 2), '| zeros 3x500 avg', round(slope(smooth(kz3)), 2),
      '| GUE sim', round(slope(kgue), 2), '| GOE sim', round(slope(kgoe), 2), '| theory GUE 1.00, GOE', round(slope(th_goe), 2))
err = lambda k, th: float(np.sqrt(np.mean((smooth(k)[m] - th[m])**2)))
print('distance of zeros to GUE theory', round(err(kz3, th_gue), 3), 'to GOE theory', round(err(kz3, th_goe), 3))
json.dump(dict(tau=taus.tolist(), kz=smooth(kz3).tolist(), gue=th_gue.tolist(), goe=th_goe.tolist(), kgue=kgue.tolist(), kgoe=kgoe.tolist(),
               s_z=slope(smooth(kz3)), s_gue=slope(kgue), s_goe=slope(kgoe)), open('mirror.json', 'w'))
