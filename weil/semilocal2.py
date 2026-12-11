import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
def P(N): return [p for p in range(2,N+1) if N%p==0 and all(p%q for q in range(2,int(p**.5)+1))]
for N in [210,2310,30030,510510]:
    for name,w in [('0.0006',0.0006),('0.5/(logN)^2',0.5/math.log(N)**2),('0.5/logN',0.5/math.log(N))]:
        D,_,Qf,G,_,_=build(N,w); _,_,Qs,_,_,_=build(N,w,only=P(N))
        Pn=la.null_space(np.vstack([D**-0.5,D**0.5]))
        print(f'N={N:>6} w={name:>13} pole-free: full {smallest(Qf,G,Pn)[0]:+.3e} | semilocal {smallest(Qs,G,Pn)[0]:+.3e}',flush=True)
