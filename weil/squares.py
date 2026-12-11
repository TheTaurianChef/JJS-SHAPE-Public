import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def primes(N): return [p for p in range(2,N+1) if N%p==0 and all(p%q for q in range(2,int(p**.5)+1))]
def sets(N):
    base=[d for d in range(1,N+1) if N%d==0]; P=primes(N)
    out={'shape':base,'shape+squares':base+[p*p for p in P],
         'shape+square multiples':base+[d*p for d in base for p in P if d%p==0]}
    if len(P)<=5: out['all divisors of N^2']=[d for d in range(1,N*N+1) if (N*N)%d==0]
    return out
def fake(N,w,D,j=0,delta=0.1):
    D_,L,Q,G,U,ph=build(N,w,D); g0=Z[j]
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2
    Dl=np.subtract.outer(L,L); tp=g0+1j*delta
    F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))
    T=2*Phi(g0).real*np.cos(g0*Dl)
    return len(D_),smallest(Q,G)[0],smallest(Q-T+F,G)[0]
for N in [2310,30030]:
  for rname,w in [('0.5/(logN)^2',0.5/math.log(N)**2),('0.5/logN',0.5/math.log(N))]:
    for name,D in sets(N).items():
        m,a,b=fake(N,w,D)
        print(f'N={N} {rname:>13} {name:>24}: {m:>3} bumps, smallest {a:.3e}, with bad zero {b:.3e}',flush=True)
