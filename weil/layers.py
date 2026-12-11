import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy')); w=0.05
def divs(M): return [d for d in range(1,M+1) if M%d==0]
def pf(M): return [p for p in range(2,M+1) if M%p==0 and all(p%q for q in range(2,int(p**.5)+1))]
rows=[('layer 0: 2310 shape',2310),
      ('+ outside-prime layer x13',30030),
      ('+ outside-prime layers x13, x17',510510),
      ('+ inner layer (shape inside shape): 2310^2',2310**2),
      ('inner layer of 210 + outside layers x11, x13',210**2*11*13)]
for name,M in rows:
    D=divs(M) if M<10**6 else None
    if D is None:
        P=pf(M); D=[1]
        for p in P:
            e=0; m=M
            while m%p==0: m//=p; e+=1
            D=[d*p**k for d in D for k in range(e+1)]
    S=pf(M)
    D_,L,Q,G,U,ph=build(M,w,D); _,_,Qs,_,_,_=build(M,w,D,only=S)
    Pn=la.null_space(np.vstack([D_**-0.5,D_**0.5]))
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
    F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
    nneed=int(M/math.log(M))
    print(f'{name:<46} size {M:>12,} {len(D_):>4} bumps | holds {len(S)} primes, needs ~{nneed:,} | full {smallest(Q,G)[0]:+.2e} | own primes only {smallest(Qs,G,Pn)[0]:+.2e} | bad zero {smallest(Q+F,G)[0]:+.2e}',flush=True)
