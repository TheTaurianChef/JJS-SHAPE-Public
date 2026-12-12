import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np, json, time
sys.path.insert(0,_HERE); import gue as G, design_pool as P
rng=np.random.default_rng(42); pool=P.pool(rng)
rows=[]; t=time.time()
for i in range(60000):
    T=rng.uniform(1000,1900); w=np.log(T/(2*np.pi))/(G.n-1); dens=np.log(T/(2*np.pi))/(2*np.pi); R=np.pi/w+8/dens
    x=pool[rng.integers(len(pool))]*w; m=int(round(2*R*dens))+6
    u=G.gue_block(m,rng); u=u-u.mean()+rng.uniform(-.5,.5); local=T+u/dens; local=local[np.abs(local-T)<R]
    r=G.room_with(T,x,w,local,R)
    win=np.sort(local[np.abs(local-T)<np.pi/w+1/dens]); g=np.diff(win)*dens
    rows.append((r,g.min() if len(g) else 9))
    if (i+1)%10000==0:
        A=np.array(rows)[:,0]; print(f"{i+1} facets ({time.time()-t:.0f}s): min {A.min():.4f}",flush=True)
A=np.array(rows); r=A[:,0]
for e in (0.3,0.2,0.1,0.05,0.02,0.01): print(f"share below {e}: {np.mean(r<e):.5f}  ({int(np.sum(r<e))} facets)")
o=np.argsort(r)[:10]; print("smallest 10:",np.round(r[o],4).tolist()); print("their closest gap (mean spacings):",np.round(A[o,1],3).tolist(),"| median all",round(np.median(A[:,1]),3))
print("corr(log room, log closest gap):",round(np.corrcoef(np.log(r),np.log(A[:,1]))[0,1],3))
json.dump(A.tolist(),open(_os.path.join(_HERE,'gue_big.json'),'w'))
