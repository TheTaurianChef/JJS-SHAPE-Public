import numpy as np, math, scipy.linalg as la, sys, time
import importlib
mod=importlib.import_module(sys.argv[1]); pw=float(sys.argv[2]); N=int(sys.argv[3])
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
w=0.5/math.log(N); D0=[d for d in range(1,N+1) if N%d==0]; t=time.time()
mod.POW=pw; D,L,Q,G,U,ph=mod.build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
R=np.zeros((m,m))
for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
Phi=lambda s: np.trapezoid(ph*np.exp(1j*s*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
print(f'{sys.argv[1]} cos^{pw} N={N}: even-half margin {mod.smallest(Q,G,E)[0]:+.4e} | bad zero {mod.smallest(Q+F,G,E)[0]:+.3e} ({time.time()-t:.0f}s)',flush=True)
