import numpy as np, sys, time
sys.path.insert(0,'../cubes'); from rsz import Z
from scipy.optimize import brentq
import mpmath as mp
T0,T1,dt=14.0,20000.0,0.004
t=np.arange(T0,T1,dt); t0=time.time()
z=np.concatenate([Z(t[i:i+200000]) for i in range(0,len(t),200000)])
print(f'{len(t)} evaluations in {time.time()-t0:.0f}s',flush=True)
idx=np.nonzero(np.sign(z[:-1])*np.sign(z[1:])<0)[0]
g=np.array([brentq(lambda x: float(Z(np.array([x]))[0]),t[i],t[i+1],xtol=1e-12) for i in idx])
# count check: N(T) = theta(T)/pi + 1 + S(T); use mpmath's nzeros-free check via Gram-type formula at block ends
def Nsmooth(T): return float(mp.siegeltheta(T)/mp.pi+1)
for T in (1000,5000,10000,19990):
    print(f'T={T}: found {np.sum(g<T)}, smooth count {Nsmooth(T):.1f}')
# exact check at the end with mpmath (Backlund-type): compare to mp.nzeros
n_exact=int(mp.nzeros(19990)); print('mpmath nzeros(19990) =',n_exact,' found',int(np.sum(g<19990)))
np.save('zeta_zeros_20000.npy',g)
