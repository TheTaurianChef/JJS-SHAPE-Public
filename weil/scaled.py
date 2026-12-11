import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
N=510510; nuc=[d for d in range(1,N+1) if N%d==0]; Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
sets={'nucleus only':(nuc,[2,3,5,7,11,13,17]),
      'nucleus + copy x19':(nuc+[d*19 for d in nuc],[2,3,5,7,11,13,17,19]),
      'nucleus + copies x19, x23':(nuc+[d*19 for d in nuc]+[d*23 for d in nuc],[2,3,5,7,11,13,17,19,23]),
      'full next primorial 9,699,690':([d for d in range(1,9699691) if 9699690%d==0],[2,3,5,7,11,13,17,19])}
w=0.05
for name,(D,pr) in sets.items():
    D_,L,Q,G,U,ph=build(N,w,D); _,_,Qs,_,_,_=build(N,w,D,only=pr)
    Pn=la.null_space(np.vstack([D_**-0.5,D_**0.5]))
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
    F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
    print(f'{name:<32}{len(D_):>5} bumps | full {smallest(Q,G)[0]:+.3e} | pole-free {smallest(Q,G,Pn)[0]:+.3e} | only its own primes (pole-free) {smallest(Qs,G,Pn)[0]:+.3e} | bad zero {smallest(Q+F,G)[0]:+.3e}',flush=True)
