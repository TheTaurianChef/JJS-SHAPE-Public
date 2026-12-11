import numpy as np, math, time, scipy.linalg as la
import fastbuild as fb
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def run(N,a):
    w=0.5/math.log(N); P=[p for p in range(2,40) if N%p==0 and all(p%q for q in range(2,p))]; D0=[1]
    for p in P: D0=D0+[d*p for d in D0]
    D,L,Q,G,U,ph=fb.build(D0,w,fb.plateau(a)); m=len(D); idx={int(round(d)):i for i,d in enumerate(D)}
    R=np.zeros((m,m))
    for i,d in enumerate(D): R[i,idx[N//int(round(d))]]=1
    vals,vecs=la.eigh(R); E=vecs[:,np.isclose(vals,1)]
    Phi=lambda s: np.trapezoid(ph*np.exp(1j*s*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
    F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
    return fb.smallest(Q,G,E),fb.smallest(Q+F,G,E)
for a in [0.5,0.6,0.7,0.8,0.9]:
    r=[run(N,a) for N in [510510,9699690,223092870]]
    print(f'plateau {a}: '+' | '.join(f'{m:.2e} ({b:+.2f})' for m,b in r)+f' | drop 510k->9.7M {r[0][0]/r[1][0]:.1f}, 9.7M->223M {r[1][0]/r[2][0]:.1f}',flush=True)
