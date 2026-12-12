import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, numpy as np, json
sys.path.insert(0,_HERE); sys.path.insert(0,_os.path.join(_HERE,'..'))
import gue as G, zside as Zs, design as D
n=6; rng=np.random.default_rng(23); x1=D.designed_positions(n,1.0,rng)   # one fixed design (unit w), scaled per facet
Zreal=Zs.Z.copy()
def facet(kind,rng):
    T=rng.uniform(1000,1900); w=np.log(T/(2*np.pi))/(n-1); dens=np.log(T/(2*np.pi))/(2*np.pi); R=np.pi/w+8/dens
    if kind=='real': local=Zreal[np.abs(Zreal-T)<R]
    else:
        m=int(round(2*R*dens))+6; u=G.gue_block(m,rng); u=u-u.mean()+rng.uniform(-.5,.5); local=T+u/dens; local=local[np.abs(local-T)<R]
    r=G.room_with(T,x1*w,w,local,R)
    u=np.sort((local-T)*dens); Wu=np.pi/w*dens   # window half-width in mean spacings (=2.5)
    st=u[np.abs(u)<Wu+3]; inw=u[np.abs(u)<Wu]; g=np.diff(st)
    j=np.arange(len(st)); a=np.polyfit(j,st,1); mis=np.sqrt(np.mean((st-np.polyval(a,j))**2))
    return dict(room=r,count_dev=len(inw)-2*Wu,cv=g.std()/g.mean(),gmin=g.min(),gmax=g.max(),centroid=inw.mean() if len(inw) else 0,misfit=mis,slope=a[0],
                edge_in=min(Wu-np.abs(inw)) if len(inw) else 0, edge_out=min(np.abs(u[np.abs(u)>=Wu])-Wu))
rows=[facet('gue',rng) for _ in range(5000)]; real=[facet('real',rng) for _ in range(400)]
json.dump(dict(gue=rows,real=real),open(_os.path.join(_HERE,'polygon.json'),'w'),default=float)
def analyse(rows,lab):
    y=np.log([r['room'] for r in rows]); keys=['count_dev','cv','gmin','gmax','centroid','misfit','slope','edge_in','edge_out']
    print(f"\n{lab}: {len(rows)} facets, room median {np.exp(np.median(y)):.2f}")
    for k in keys:
        v=np.array([r[k] for r in rows]); v2=np.abs(v) if k in ('centroid','count_dev') else v
        print(f"  {k:10s} corr with log room {np.corrcoef(v2,y)[0,1]:+.2f}")
    X=np.column_stack([np.ones(len(y))]+[np.array([r[k] for r in rows]) for k in keys]+[np.abs(np.array([r[k] for r in rows])) for k in ('centroid','count_dev')]+[np.array([r[k] for r in rows])**2 for k in ('cv','misfit','count_dev','centroid')])
    b,*_=np.linalg.lstsq(X,y,rcond=None); res=y-X@b; print(f"  all polygon features together explain {1-res.var()/y.var():.0%} of the variation in log room")
    return b,X
b,X=analyse(rows,"random-matrix zeros"); analyse(real,"real zeros")
# quintiles of misfit
mis=np.array([r['misfit'] for r in rows]); room=np.array([r['room'] for r in rows]); qs=np.quantile(mis,[0,.2,.4,.6,.8,1])
print("\nroom by regularity of the polygon (misfit from an evenly spaced row, quintiles):")
for i in range(5):
    m=(mis>=qs[i])&(mis<=qs[i+1]); print(f"  misfit {qs[i]:.2f}-{qs[i+1]:.2f}: median room {np.median(room[m]):.2f}, weakest {room[m].min():.3f}, share below 0.3 {np.mean(room[m]<0.3):.3f}")
