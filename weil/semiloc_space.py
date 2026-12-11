import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def piece(lam2,w=0.05,only=None):
    a=0.5*math.log(lam2)                      # functions supported in log-window [-a, a]
    pos=np.arange(-a+w,a-w+1e-9,w/2)          # overlapping bumps fill the window
    D,L,Q,G,U,ph=build(2,w,np.exp(pos),only=only)
    gv,gV=la.eigh(G); k=gv>1e-10*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Q@S); c=S@V[:,0]
    t=np.linspace(1,60,12000); ph_hat=np.array([np.trapezoid(ph*np.exp(1j*tt*U),U) for tt in t])
    F=(ph_hat*(np.exp(1j*np.outer(t,L))@c)); F=F.real if np.linalg.norm(F.real)>np.linalg.norm(F.imag) else F.imag
    i=np.nonzero(np.sign(F[:-1])!=np.sign(F[1:]))[0]; zs=t[i]
    m=[np.min(np.abs(zs-g)) for g in Z[Z<60]] if len(zs) else []
    return len(D),ev[0],ev[1],m
def primes(n): return [p for p in range(2,n+1) if all(p%q for q in range(2,int(p**.5)+1))]
print('Semilocal piece: functions on [1/lambda, lambda]; exactly the primes p <= lambda^2 enter (plus infinity).')
for lam2 in [11,30,100,250]:
    n,e0,e1,m=piece(lam2)
    S=primes(lam2)
    print(f'lambda^2={lam2:>4}: S = {{inf, {S[0]}..{S[-1]}}} ({len(S)} primes), {n} bumps | lowest {e0:+.3e}, next {e1:+.3e} | ground-state zeros within 0.05 of zeta zeros below 60: {sum(x<0.05 for x in m)}/{len(m)}',flush=True)
# drop some primes from S: the piece must contain every prime up to lambda^2
for lam2,drop in [(250,'primes above 100'),(250,'primes above 30'),(100,'the prime 2')]:
    S=primes(lam2); keep=[p for p in S if (p<=100 if drop=='primes above 100' else p<=30 if drop=='primes above 30' else p!=2)]
    n,e0,e1,m=piece(lam2,only=keep)
    print(f'lambda^2={lam2}, dropping {drop}: lowest {e0:+.3e}')
