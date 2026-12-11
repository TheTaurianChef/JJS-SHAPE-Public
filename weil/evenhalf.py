import numpy as np, math, scipy.linalg as la
import fixedw
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy')); N=510510; D0=[d for d in range(1,N+1) if N%d==0]
R=None
for pw,name in [(2,'cos^2 (used all night)'),(4,'cos^4 (rounder)'),(8,'cos^8 (sharper peak)'),(1,'cos^1 (blunter)')]:
    fixedw.POW=pw
    for w in [0.05,0.0385]:
        D,L,Q,G,U,ph=build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
        R=np.zeros((m,m)); 
        for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
        vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
        Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
        F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
        marg=smallest(Q,G,E)[0]; dent=smallest(Q+F,G,E)[0]
        print(f'{name:<24} w={w}: even-half margin {marg:+.2e} | with bad zero {dent:+.2e} | caught: {dent<0} | dent/margin {abs(dent-marg)/marg:.1e}',flush=True)
