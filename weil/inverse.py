import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
N=2310; nuc=[d for d in range(1,N+1) if N%d==0]; Qs_=[13,17,19,23]; Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
S=[2,3,5,7,11]+Qs_
sets={'nucleus (2310 shape)':nuc,
      'nucleus + copies d*q':nuc+[d*q for d in nuc for q in Qs_],
      'nucleus + inverse copies d/q':nuc+[d/q for d in nuc for q in Qs_],
      'nucleus + copies and inverses':nuc+[d*q for d in nuc for q in Qs_]+[d/q for d in nuc for q in Qs_]}
for w in [0.05,0.0385]:
  print(f'w = {w}')
  for name,D in sets.items():
    D_,L,Q,G,U,ph=build(N,w,D); _,_,Qs,_,_,_=build(N,w,D,only=S)
    Pn=la.null_space(np.vstack([D_**-0.5,D_**0.5]))
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]
    def bad(d):
        tp=g0+1j*d; return 2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
    print(f'  {name:<32}{len(D_):>4} bumps | full {smallest(Q,G)[0]:+.2e} | only primes 2..23 (pole-free) {smallest(Qs,G,Pn)[0]:+.2e} | bad zero 0.1 {smallest(Q+bad(0.1),G)[0]:+.2e} | 0.3 {smallest(Q+bad(0.3),G)[0]:+.2e}',flush=True)
