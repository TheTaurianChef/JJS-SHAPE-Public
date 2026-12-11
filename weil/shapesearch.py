import numpy as np, math, scipy.linalg as la, sys
import fixedw
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
pows=[float(a) for a in sys.argv[1].split(',')]; Ns=[int(a) for a in sys.argv[2].split(',')]
for pw in pows:
    fixedw.POW=pw; row=[]
    for N in Ns:
        w=0.5/math.log(N); D0=[d for d in range(1,N+1) if N%d==0]
        D,L,Q,G,U,ph=build(N,w,D0); m=len(D); idx={int(d):i for i,d in enumerate(D)}
        R=np.zeros((m,m))
        for i,d in enumerate(D.astype(int)): R[i,idx[N//d]]=1
        vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
        Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
        F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
        row.append((N,smallest(Q,G,E)[0],smallest(Q+F,G,E)[0]))
    s=' | '.join(f'{N}: {m:.2e} ({"caught" if b<0 else "missed"} {b:+.2f})' for N,m,b in row)
    dec=' '.join(f'{row[i][1]/row[i+1][1]:.1f}' for i in range(len(row)-1))
    print(f'cos^{pw:<5}: {s} | shrink per step {dec}',flush=True)
