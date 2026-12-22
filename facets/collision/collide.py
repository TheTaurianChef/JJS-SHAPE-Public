import numpy as np, json, math
from scipy.integrate import quad
g=np.load('zeta_zeros_20000.npy')
d=np.diff(g); mid=(g[1:]+g[:-1])/2; s=d*np.log(mid/(2*np.pi))/(2*np.pi)   # normalized gaps (mean 1)
print('zeros',len(g),' mean normalized gap',s.mean().round(4))
order=np.argsort(s)
print('closest pairs (Lehmer pairs): height, gap, normalized gap')
for i in order[:8]: print(f'  {g[i]:.4f} & {g[i+1]:.4f}: gap {d[i]:.4f}, normalized {s[i]:.4f}')
# small-gap share: data vs GUE (Wigner surmise beta=2) vs Poisson
gue=lambda x: (32/math.pi**2)*x*x*math.exp(-4*x*x/math.pi)
res={}
for c in (0.05,0.1,0.2,0.3,0.5):
    dat=np.mean(s<c); G=quad(gue,0,c)[0]; P=1-math.exp(-c)
    res[c]=(float(dat),G,P); print(f'share of gaps < {c}: zeta {dat:.5f}   GUE {G:.5f}   Poisson (no repulsion) {P:.5f}')
# backward heat flow collision time (de Bruijn-Newman normalization: x = 2*gamma, dx_k/dt = 2 sum 1/(x_k - x_j))
X=2*g
def tcollide(i,K=60):
    lo,hi=max(0,i-K),min(len(X),i+K+2); x=X[lo:hi].copy(); k=i-lo; t=0.0
    gap0=x[k+1]-x[k]; h=gap0**2/400
    while True:
        D=x[:,None]-x[None,:]; np.fill_diagonal(D,np.inf); v=-2*np.sum(1/D,1)   # backward in time: attract
        x=x+h*v; t+=h; gap=x[k+1]-x[k]
        if gap<1e-3*gap0: return t
        h=min(gap**2/400, h*1.5)
# isolated-pair formula t = gap^2/8 for comparison
out=[]
for i in order[:40]:
    tc=tcollide(i); out.append((float(g[i]),float(s[i]),tc,float((2*d[i])**2/8)))
print('collision time backward (heat flow), closest 12 pairs: height, normalized gap, with neighbours, isolated pair')
for o in out[:12]: print('  %.3f  %.4f  %.3e  %.3e'%o)
# trend: smallest collision time per height block (over the 15 closest pairs in each block)
blocks=[(14,2000),(2000,5000),(5000,10000),(10000,15000),(15000,20000)]
trend=[]
for a,b in blocks:
    ids=[i for i in order if a<=g[i]<b][:15]
    tm=min(tcollide(i) for i in ids); trend.append((a,b,tm))
    print(f'heights {a}-{b}: smallest collision time {tm:.3e}')
json.dump(dict(closest=[(float(g[i]),float(s[i])) for i in order[:20]],shares={str(k):v for k,v in res.items()},collide=out,trend=trend),open('collide.json','w'),indent=1)
