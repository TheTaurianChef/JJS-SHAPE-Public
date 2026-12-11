import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def primes(n): return [p for p in range(2,n+1) if all(p%q for q in range(2,int(p**.5)+1))]
w=0.05
for n in [10,12,16]:
    M=math.lcm(*range(1,n+1)); D=[d for d in range(1,M+1) if M%d==0]; S=primes(n)
    D_,L,Q,G,U,ph=build(M,w,D); _,_,Qs,_,_,_=build(M,w,D,only=S)
    Pn=la.null_space(np.vstack([D_**-0.5,D_**0.5]))
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
    F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
    print(f'lcm(1..{n}) = {M:,}: {len(D_)} sub-polygons, primes {S[0]}..{S[-1]} | full {smallest(Q,G)[0]:+.2e} | only its own primes (pole-free) {smallest(Qs,G,Pn)[0]:+.2e} | bad zero 0.1 {smallest(Q+F,G)[0]:+.2e} | primes the window needs: up to {M**2:.1e}',flush=True)
