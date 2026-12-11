import numpy as np, math, scipy.linalg as la, sys
import fixedw
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
Ns=[int(a) for a in sys.argv[1:]]
for N in Ns:
    D0=[d for d in range(1,N+1) if N%d==0]
    for wname,w in [('0.5/logN',0.5/math.log(N))]:
        out=[]
        for pw in [1,2]:
            fixedw.POW=pw
            D,L,Q,G,U,ph=build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
            R=np.zeros((m,m))
            for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
            vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
            Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
            F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
            out.append((smallest(Q,G,E)[0],smallest(Q+F,G,E)[0]))
        (m1,b1),(m2,b2)=out
        print(f'N={N:>8} w={wname:<8}({w:.4f}): blunt margin {m1:+.2e}, bad zero {b1:+.2e} | cos^2 margin {m2:+.2e}, bad zero {b2:+.2e} | margin ratio {m1/m2:.1f}x',flush=True)
