"""Cut the stained-glass window of the zeros into quadrants, slices and rings and measure its geometry vs controls."""
import numpy as np, json
from math import pi, e
from scipy.spatial import Voronoi
rng=np.random.default_rng(5)
GA=pi*(3-5**.5)
z=np.load('data/zeros1500.npy'); z=z[z>14]; u=z/(2*pi)*np.log(z/(2*pi*e))+7/8; real=np.diff(u); real/=real.mean(); N=len(real)
FIB={1,2,3,5,8,13,21,34,55,89,144,233,377}
def gue_gaps(n):
    out=[]
    while len(out)<n:
        m=200; A=rng.normal(size=(m,m))+1j*rng.normal(size=(m,m)); H=(A+A.conj().T)/2
        ev=np.linalg.eigvalsh(H)[60:140]; rho=np.sqrt(4*m-ev**2)/(2*pi); out+=list(np.diff(ev)*rho[:-1])
    g=np.array(out[:n]); return g/g.mean()
def window(g):
    a=np.cumsum(g*GA); r=np.sqrt(np.arange(1,len(g)+1)); P=np.c_[r*np.cos(a),r*np.sin(a)]
    R=np.sqrt(len(g))
    ring=np.c_[ (R+3)*np.cos(np.linspace(0,2*pi,120,endpoint=False)), (R+3)*np.sin(np.linspace(0,2*pi,120,endpoint=False))]
    vor=Voronoi(np.r_[P,ring])
    cells=[]
    for i in range(len(g)):
        reg=vor.regions[vor.point_region[i]]
        if -1 in reg or not reg: cells.append(None); continue
        V=vor.vertices[reg]
        if np.any(np.hypot(V[:,0],V[:,1])>R): cells.append(None); continue
        c=V.mean(0); V=V[np.argsort(np.arctan2(V[:,1]-c[1],V[:,0]-c[0]))]
        x,y=V[:,0],V[:,1]; area=0.5*abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))
        d1=np.roll(V,1,0)-V; d2=np.roll(V,-1,0)-V
        ang=np.degrees(np.arccos(np.clip((d1*d2).sum(1)/np.hypot(*d1.T)/np.hypot(*d2.T),-1,1)))
        cells.append((area,len(V),ang))
    nbr=[(p,q) for p,q in vor.ridge_points if p<len(g) and q<len(g)]
    return P,cells,nbr
def measure(g):
    P,cells,nbr=window(g); ok=[i for i,c in enumerate(cells) if c]
    area=np.array([cells[i][0] for i in ok]); sides=np.array([cells[i][1] for i in ok]); angs=np.concatenate([cells[i][2] for i in ok])
    th=np.arctan2(P[ok,1],P[ok,0]); rad=np.hypot(P[ok,0],P[ok,1]); gg=g[ok]
    out=dict(hex=float((sides==6).mean()),angle_sd=float(np.std(angs-np.mean(angs))),area_cv=float(area.std()/area.mean()),
             fib=float(np.mean([abs(p-q) in FIB for p,q in nbr])),
             nbr_corr=float(np.corrcoef([g[p] for p,q in nbr],[g[q] for p,q in nbr])[0,1]))
    # regional spread (max-min across regions) of mean area and hexagon share
    def spread(lab,k):
        ma=[area[lab==j].mean() for j in range(k)]; hx=[(sides[lab==j]==6).mean() for j in range(k)]; mg=[gg[lab==j].mean() for j in range(k)]
        return float((max(ma)-min(ma))/area.mean()), float(max(hx)-min(hx)), float(max(mg)-min(mg))
    q=((th+pi)//(pi/2)).astype(int)%4; s12=((th+pi)//(pi/6)).astype(int)%12; rg=np.minimum((rad/rad.max()*5).astype(int),4)
    for name,lab,k in (('quad',q,4),('slice12',s12,12),('ring5',rg,5)):
        a,h,m=spread(lab,k); out[name+'_area_spread']=a; out[name+'_hex_spread']=h; out[name+'_gap_spread']=m
    return out
res={'real':measure(real),'sunflower':measure(np.ones(N))}
ctr={k:[] for k in ('gue','poisson','shuffled')}
for t in range(60):
    ctr['gue'].append(measure(gue_gaps(N))); p=rng.exponential(size=N); ctr['poisson'].append(measure(p/p.mean()))
    ctr['shuffled'].append(measure(rng.permutation(real)))
keys=list(res['real'])
summary={}
for k in keys:
    row={'real':res['real'][k],'sunflower':res['sunflower'][k]}
    for c in ctr:
        v=np.array([m[k] for m in ctr[c]]); row[c+'_mean']=float(v.mean()); row[c+'_sd']=float(v.std())
        row[c+'_pct_real_above']=float((v>=res['real'][k]).mean())
    summary[k]=row
for k,r in summary.items():
    print(f"{k:20s} real {r['real']:.3f} | sunflower {r['sunflower']:.3f} | GUE {r['gue_mean']:.3f}±{r['gue_sd']:.3f} (share>=real {r['gue_pct_real_above']:.2f}) | shuffled {r['shuffled_mean']:.3f}±{r['shuffled_sd']:.3f} ({r['shuffled_pct_real_above']:.2f}) | Poisson {r['poisson_mean']:.3f}±{r['poisson_sd']:.3f}")
json.dump(summary,open('experiments/glassgeom.json','w'),indent=1)
