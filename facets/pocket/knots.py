import numpy as np, mpmath as mp, json
from scipy.stats import spearmanr
mp.mp.dps=15
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>20)&(Z<500)]
O=np.array(json.load(open('facets/pocket/onepoints.json')))
d=lambda s: mp.zeta(s,1,1); rows=[]
for a,b in zip(Z[:-1],Z[1:]):
    star=None
    for x0 in (0.52,0.6,0.8,1.2):
        try:
            r=mp.findroot(d,mp.mpc(x0,(a+b)/2))
            if a<r.imag<b and 0.5<r.real<3: star=float(r.real)-0.5; break
        except Exception: pass
    mg=2*np.pi/np.log((a+b)/2/(2*np.pi)); inside=O[(O[:,1]>a)&(O[:,1]<b)]
    one=float(np.min(np.abs(inside[:,0]-0.5))) if len(inside) else None
    rows.append(dict(a=float(a),b=float(b),gap=float((b-a)/mg),star=star,one=one))
json.dump(rows,open('facets/pocket/knots.json','w'))
R=[r for r in rows if r['star'] is not None]
g=np.array([r['gap'] for r in R]); s=np.array([r['star'] for r in R])
print('gaps',len(rows),'with star',len(R),'gap-star rho %.2f'%spearmanr(g,s)[0])
W=[r for r in R if r['one'] is not None]; g2=np.array([r['gap'] for r in W]); s2=np.array([r['star'] for r in W]); o2=np.array([r['one'] for r in W])
print('gaps with a one-point',len(W),'of',len(rows))
print('one vs gap rho %.2f p=%.3f'%spearmanr(o2,g2),' one vs star rho %.2f p=%.3f'%spearmanr(o2,s2))
# tightest 10%
k=max(1,len(W)//10); tg=set(np.argsort(g2)[:k]); ts=set(np.argsort(s2)[:k]); to=set(np.argsort(o2)[:k])
print('top10%: gap&star',len(tg&ts),'gap&one',len(tg&to),'star&one',len(ts&to),'all three',len(tg&ts&to),'of',k,' chance per pair ~%.1f'%(k*k/len(W)))
# do one-points avoid / prefer tight gaps?
allg=np.array([r['gap'] for r in rows]); has=np.array([r['one'] is not None for r in rows])
print('median gap with a one-point %.2f, without %.2f'%(np.median(allg[has]),np.median(allg[~has])))
for x in sorted(W,key=lambda r:r['one'])[:5]: print('closest one-points:',x)
