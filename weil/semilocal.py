import numpy as np, math
from fixedw import build, smallest
def P(N): return [p for p in range(2,N+1) if N%p==0 and all(p%q for q in range(2,int(p**.5)+1))]
for N in [30,210,2310,30030,510510]:
    for name,w in [('0.0006',0.0006),('0.5/(logN)^2',0.5/math.log(N)**2),('0.5/logN',0.5/math.log(N))]:
        _,_,Qf,G,_,_=build(N,w); _,_,Qs,_,_,_=build(N,w,only=P(N)); _,_,Qa,_,_,_=build(N,w,only=[])
        print(f'N={N:>6} w={name:>13}: full {smallest(Qf,G)[0]:+.3e} | semilocal (primes of N only) {smallest(Qs,G)[0]:+.3e} | infinity+pole only {smallest(Qa,G)[0]:+.3e}',flush=True)
