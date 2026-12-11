import numpy as np, math, time, sys, scipy.linalg as la
import fastbuild as fb
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
N=int(sys.argv[1]); w=0.5/math.log(N)
P=[p for p in range(2,40) if N%p==0 and all(p%q for q in range(2,p))]
D0=[1]
for p in P: D0=D0+[d*p for d in D0]
for name,pr in [('plateau 0.7',fb.plateau(0.7)),('cos^2',fb.cos2)]:
    t=time.time(); D,L,Q,G,U,ph=fb.build(D0,w,pr); m=len(D); idx={int(round(d)):i for i,d in enumerate(D)}
    R=np.zeros((m,m))
    for i,d in enumerate(D): R[i,idx[N//int(round(d))]]=1
    vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
    Phi=lambda s: np.trapezoid(ph*np.exp(1j*s*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
    F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
    print(f'N={N:,} ({m} bumps, w={w:.4f}) {name}: even-half margin {fb.smallest(Q,G,E):+.4e} | bad zero {fb.smallest(Q+F,G,E):+.3e} ({time.time()-t:.0f}s)',flush=True)
