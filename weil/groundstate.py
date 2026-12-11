import numpy as np, math, scipy.linalg as la
from fixedw import build
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def ground(N,w,tol=1e-9):
    D,L,Q,G,U,ph=build(N,w)
    gv,gV=la.eigh(G); k=gv>tol*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Q@S); c=S@V[:,0]
    par=np.dot(c,c[::-1])/np.dot(c,c)       # D sorted, so reversed index = N/d
    return D,L,c,U,ph,ev[0],par
def zeros_of_wave(N,w,T):
    D,L,c,U,ph,lam,par=ground(N,w)
    t=np.linspace(0.01,T,int(T*200))
    ph_hat=np.array([np.trapezoid(ph*np.exp(1j*tt*U),U) for tt in t])
    F=ph_hat*(np.exp(1j*np.outer(t,L-L.mean()))@c)     # centred transform
    F=F.real if par>0 else F.imag
    idx=np.nonzero(np.sign(F[:-1])!=np.sign(F[1:]))[0]
    zs=t[idx]-F[idx]*(t[idx+1]-t[idx])/(F[idx+1]-F[idx])
    return lam,par,zs
for N,w,T in [(2310,0.2,60),(30030,0.2,60),(30030,0.05,120),(510510,0.05,120),(510510,0.0385,150)]:
    lam,par,zs=zeros_of_wave(N,w,T)
    zt=Z[Z<T]
    near=[np.min(np.abs(zs-g)) for g in zt]
    extra=[z for z in zs if np.min(np.abs(Z-z))>0.5]
    print(f'N={N} w={w}: lowest value {lam:.2e}, symmetry {"even" if par>0 else "odd"} ({par:+.3f}); wave has {len(zs)} zeros below {T}, zeta has {len(zt)}')
    print('   distance from each zeta zero to nearest wave zero:',' '.join(f'{d:.3f}' for d in near))
    print('   wave zeros not near any zeta zero:',' '.join(f'{z:.2f}' for z in extra))
