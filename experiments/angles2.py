import numpy as np, math
from angles import P, two_squares
th=[]
for p in P:
    a,b=two_squares(p); t=math.atan2(b,a)
    th.append(min(t,math.pi/2-t))      # fold the mirror: angle in [0, pi/4]
th=np.array(th); n=len(th)
d=np.abs(np.diff(th))
# compare with independent random angles in [0, pi/4]
rng=np.random.default_rng(1); r=rng.uniform(0,math.pi/4,n); dr=np.abs(np.diff(r))
print('primes:',n)
print('mean |change in angle|: primes %.4f  random %.4f  (exact random value pi/12 = %.4f)'%(d.mean(),dr.mean(),math.pi/12))
print('correlation of consecutive angles: primes %+.4f  random %+.4f'%(np.corrcoef(th[:-1],th[1:])[0,1],np.corrcoef(r[:-1],r[1:])[0,1]))
print('share of steps under 1 degree: primes %.2f%%  random %.2f%%'%(100*np.mean(d<math.pi/180),100*np.mean(dr<math.pi/180)))
# Hecke angle waves: sum of cos(4k*theta) over primes up to x, divided by sqrt(count)
full=[]
for p in P:
    a,b=two_squares(p); full.append(math.atan2(b,a))
full=np.array(full); Parr=np.array(P)
for k in [1,2,3,4]:
    w=np.cumsum(np.cos(4*k*full))
    vals=[]
    for X in [10**4,10**5,10**6,10**7]:
        c=np.searchsorted(Parr,X,side='right'); vals.append(w[c-1]/math.sqrt(c))
    print(f'Hecke wave k={k}: sum/sqrt(count) at 1e4..1e7 =', ' '.join(f'{v:+.3f}' for v in vals))
