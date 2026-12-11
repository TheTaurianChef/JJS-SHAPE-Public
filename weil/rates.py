import numpy as np, math, scipy.linalg as la
from fixedw import build, smallest
Ns=[6,30,210,2310,30030,510510]
rates={'0.5/logN':lambda N:0.5/math.log(N),'0.5/(logN)^2':lambda N:0.5/math.log(N)**2,'1/sqrtN':lambda N:1/math.sqrt(N)}
for name,f in rates.items():
    for N in Ns:
        w=f(N); D,L,Q,G,U,ph=build(N,w)
        ev,n=smallest(Q,G); P=la.null_space(np.vstack([D**-0.5,D**0.5])); evp,_=smallest(Q,G,P)
        print(f'{name:>13} N={N:>7} w={w:.5f} smallest {ev:.3e} pole-free {evp:.3e}',flush=True)
