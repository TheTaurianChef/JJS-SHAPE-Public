import numpy as np, json
from math import gcd
from scipy.spatial import ConvexHull
def spokes(M): return [r for r in range(M) if gcd(r,M)==1]
def sphere(n,R,rot=0.0):
    i=np.arange(n)+0.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**0.5)*i+rot
    return R*np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]
shells=[sphere(len(spokes(M)),k+1,0.3*k) for k,M in enumerate([6,30,210])]
G=np.random.default_rng(0).normal(size=(400000,3))
def W(P):
    P=np.atleast_2d(P); return float(np.sqrt(2*np.pi)*np.max(G@P.T,axis=1).mean())
res={}
res['shell 1 (wheel 6, 2 sites)']=W(shells[0]); res['shell 2 (wheel 30, 8 sites)']=W(shells[1]); res['shell 3 (wheel 210, 48 sites)']=W(shells[2])
allp=np.vstack(shells); res['one bit shared on all 3 shells']=W(allp); res['all shells + centre']=W(np.vstack([allp,[[0,0,0]]]))
res['three separate bits, one per shell (sum)']=res['shell 1 (wheel 6, 2 sites)']+res['shell 2 (wheel 30, 8 sites)']+res['shell 3 (wheel 210, 48 sites)']
flat=allp.copy(); flat[:,2]=0; h=ConvexHull(flat[:,:2]); res['squashed flat: W']=W(flat); res['squashed flat: half perimeter']=float(h.area/2)
res['full sphere radius 3 (exact 4R)']=12.0
for k,v in res.items(): print(f'{k:42s} {v:8.3f}')
json.dump(res,open('experiments/onion.json','w'),indent=1)
