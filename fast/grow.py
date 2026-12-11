import numpy as np, math, time
exec(open('count.py').read().split("P9=")[0])
PR=[2,3,5,7,11,13,17,19,23,29,31]
dens={}
for k in range(4,12):
    t=time.time(); P=PR[:k]; E=engine(P); N=math.prod(P)
    # level density (levels per unit energy) in the bulk: middle half of positive levels
    n=len(E); a,b=E[n//8],E[n//2]; rho=(n//2-n//8)/(b-a)
    dens[k]=(math.log(N),rho,E)
    print(f'k={k:2d} log N={math.log(N):6.2f}  positive levels {n:5d}  bulk density {rho:7.3f}  density/logN {rho/math.log(N):.3f}  ({time.time()-t:.0f}s)',flush=True)
np.save('growdens.npy',np.array([[k,dens[k][0],dens[k][1]] for k in dens]))
