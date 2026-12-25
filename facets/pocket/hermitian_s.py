# The Hermitian S curve (Jason Viera Sr. & Claude, 25 Dec 2026)
import numpy as np, json
from scipy.stats import spearmanr
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return np.nonzero(s)[0]
P=primes(1000).astype(float); L=np.log(P)
w=np.log(P**3+1)/(4*L)          # (1/2)(1/12) log(p^3+1)/(theta/6) with theta = log p
print('first terms',[(int(p),round(x,4)) for p,x in zip(P[:6],w[:6])],' limit 3/4')
for x in (1e4,1e6):
    k=P<=x**.5; print(f'x={x:.0e}: sum={w[k].sum():.3f}, (3/4)*pi(sqrt x)={0.75*k.sum():.3f}')
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[Z<200]
t=np.linspace(10,200,40000); sg=(-1.0)**np.arange(len(P))
res={}
for name,amp in (('flipped S',sg*w),('flipped S, weighted p^-1/2',sg*w/np.sqrt(P)),('unflipped, weighted p^-1/2',w/np.sqrt(P))):
    E=np.abs(np.exp(-1j*np.outer(t,L))@amp)          # distance from start to end of the snake
    # value at the zeros vs typical
    at=np.interp(Z,t,E); pct=np.mean([np.mean(E<v) for v in at])
    res[name]=dict(mean_percentile_at_zeros=float(pct))
    print(f'{name:28s} end-to-start distance at the zeros sits at percentile {pct:.2f} (0.5 = no link; low = closes up at zeros; high = opens at zeros)')
json.dump(dict(terms=w[:30].tolist(),checks=res),open('facets/pocket/hermitian_s.json','w'),indent=1)
