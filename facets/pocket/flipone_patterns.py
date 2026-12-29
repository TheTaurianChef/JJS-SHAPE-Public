import numpy as np
from math import erfc, sqrt
def pval(z): return erfc(abs(z)/sqrt(2))
for name in ("wall","rand1","rand2","rand3"):
    a=np.load(f"experiments/flipone_{name}.npy"); q=a[:,0].astype(np.int64); D=a[:,1]; z=a[:,3]
    isp=np.zeros(10**6+3,bool); isp[q]=True
    twin=(isp[np.minimum(q+2,10**6+2)])|(isp[np.maximum(q-2,0)])
    print(f"== {name}")
    if name=="wall": print("  first primes (q, change in S2 = -2D, z):",[(int(q[i]),int(-2*D[i]),round(float(z[i]),2)) for i in range(12)])
    def grp(lbl,mask):
        zz=z[mask]; m=zz.mean(); s=m*sqrt(len(zz)); print(f"  {lbl:16s} n={len(zz):6d} mean z {m:+.4f}  (z-score {s:+.2f}, p={pval(s):.2f})")
    for mod in (3,4,8,5):
        for r in range(1,mod):
            if np.gcd(r,mod)==1: grp(f"q = {r} mod {mod}",(q%mod==r)&(q>mod))
    grp("twin primes",twin); grp("not twin",~twin)
    zz=z[1:]; print(f"  neighbour correlation z_q vs z_next {np.corrcoef(z[:-1],z[1:])[0,1]:+.4f};  small q<1000 rms {np.sqrt((z[q<1000]**2).mean()):.3f}; total of all changes {int(-2*D.sum())}")
