import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
N=510510; nuc=[d for d in range(1,N+1) if N%d==0]; NP=[2,3,5,7,11,13,17]
def primes(a,b): return [p for p in range(a,b+1) if all(p%q for q in range(2,int(p**.5)+1))]
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def test(D,w,only):
    D_,L,Q,G,U,ph=build(N,w,D); _,_,Qs,_,_,_=build(N,w,D,only=only)
    Pn=la.null_space(np.vstack([D_**-0.5,D_**0.5]))
    # planted bad zero (zero #1 moved 0.1) on the full form
    Phi=lambda t: np.trapezoid(ph*np.exp(1j*t*U),U)**2; Dl=np.subtract.outer(L,L); g0=Z[0]; tp=g0+0.1j
    F=2*np.real(Phi(tp)*np.cos(tp*Dl))+2*np.real(Phi(np.conj(tp))*np.cos(np.conj(tp)*Dl))-2*Phi(g0).real*np.cos(g0*Dl)
    return len(D_),smallest(Q,G,Pn)[0],smallest(Qs,G,Pn)[0],smallest(Q+F,G)[0]
for w in [0.5/math.log(N),0.0029]:
    print(f'w = {w:.4f}')
    n,f,s,b=test(np.array(nuc,float),w,NP)
    print(f'  nucleus only                    {n:>4} bumps | full {f:+.3e} | only its own primes {s:+.3e} | with bad zero {b:+.3e}',flush=True)
    for Q in [100,400,1000]:
        sh=primes(19,Q); D=nuc+sh+[N/q for q in sh]
        n,f,s,b=test(np.array(D,float),w,NP+sh)
        print(f'  nucleus + shell of {len(sh):>3} primes ({19}..{Q}) {n:>4} bumps | full {f:+.3e} | only nucleus+shell primes {s:+.3e} | with bad zero {b:+.3e}',flush=True)
