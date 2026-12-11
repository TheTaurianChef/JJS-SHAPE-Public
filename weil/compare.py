import numpy as np, math, scipy.linalg as la
from fixedw import build
Z=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
def score(D,w=0.05,T=120,tol=1e-9):
    D,L,Q,G,U,ph=build(510510,w,D)
    gv,gV=la.eigh(G); k=gv>tol*gv.max(); S=gV[:,k]/np.sqrt(gv[k])
    ev,V=la.eigh(S.T@Q@S); c=S@V[:,0]
    t=np.linspace(0.01,T,int(T*200)); ph_hat=np.array([np.trapezoid(ph*np.exp(1j*tt*U),U) for tt in t])
    F=ph_hat*(np.exp(1j*np.outer(t,L-(L.max()+L.min())/2))@c)
    F=F.real if np.abs(F.real).sum()>np.abs(F.imag).sum() else F.imag
    i=np.nonzero(np.sign(F[:-1])!=np.sign(F[1:]))[0]; zs=t[i]-F[i]*(t[i+1]-t[i])/(F[i+1]-F[i])
    zt=Z[Z<T]; d=np.array([np.min(np.abs(zs-g)) for g in zt]) if len(zs) else np.full(len(zt),9.)
    run=int(np.argmax(d>0.01)) if np.any(d>0.01) else len(d)
    extra=sum(np.min(np.abs(Z-z))>0.5 for z in zs)
    return len(D), ev[0], int((d<=0.01).sum()), run, float(np.median(d[:20])), extra
rng=np.random.default_rng(1)
sets={'primorial divisors of 510,510':[d for d in range(1,510511) if 510510%d==0],
      'integers 1 to 128':list(range(1,129)),
      'integers spaced evenly in log, 1 to 510,510':sorted(set(int(round(510510**(j/127))) for j in range(128))),
      '7-smooth numbers, 128 spread to 510,510':None}
sm=sorted(n for n in (2**a*3**b*5**c*7**e for a in range(19) for b in range(12) for c in range(9) for e in range(7)) if n<=510510)
sets['7-smooth numbers, 128 spread to 510,510']=[sm[int(round(j*(len(sm)-1)/127))] for j in range(128)]
for s in range(3): sets[f'random integers, log-uniform (seed {s})']=sorted(set(int(round(math.exp(x))) for x in np.random.default_rng(s).uniform(0,math.log(510510),128)))
for s in range(3): sets[f'random real points, same span (seed {s})']=list(np.exp(np.random.default_rng(10+s).uniform(0,math.log(510510),128)))
print(f'{"set":<44}{"bumps":>6}{"lowest":>10}{"matched":>9}{"run":>5}{"median err":>11}{"extra":>7}')
for name,D in sets.items():
    n,lam,m,run,med,ex=score(np.array(D,float))
    print(f'{name:<44}{n:>6}{lam:>10.2e}{m:>9}{run:>5}{med:>11.4f}{ex:>7}',flush=True)
