"""Follow-up: (a) fair rigid GUE control = one long CUE spectrum (eigenphases of a random 1499x1499 unitary);
(b) box-counting fractal dimension of the glass leading, for the Pollock comparison."""
import numpy as np, json
from math import pi
import importlib.util
spec=importlib.util.spec_from_file_location('gg','experiments/glassgeom.py')
src=open('experiments/glassgeom.py').read().split('res={')[0]
g={}; exec(src,g)
rng=np.random.default_rng(9); N=g['N']; real=g['real']
def cue_gaps(n):
    A=rng.normal(size=(n+1,n+1))+1j*rng.normal(size=(n+1,n+1)); Q,R=np.linalg.qr(A); Q=Q*(np.diag(R)/abs(np.diag(R)))
    ph=np.sort(np.angle(np.linalg.eigvals(Q))); s=np.diff(ph)*(n+1)/(2*pi); return s[:n]/s[:n].mean()
fibs=[g['measure'](cue_gaps(N)) for _ in range(20)]
out={k:(float(np.mean([m[k] for m in fibs])),float(np.std([m[k] for m in fibs]))) for k in ('fib','ring5_gap_spread','ring5_area_spread','quad_hex_spread')}
print('CUE (rigid GUE):',{k:(round(a,3),round(b,3)) for k,(a,b) in out.items()})
print('real          :',{k:round(g['measure'](real)[k],3) for k in out})
# drift of the count: max |u_n - n| for real vs CUE
from math import e
z=np.load('data/zeros1500.npy'); z=z[z>14]; u=z/(2*pi)*np.log(z/(2*pi*e))+7/8; d=u-u[0]-np.arange(len(u))*(u[-1]-u[0])/(len(u)-1)
print('real max drift of count from average:',round(float(np.abs(d).max()),2))
c=np.cumsum(cue_gaps(N)); dc=c-np.arange(1,N+1)*c[-1]/N; print('CUE max drift:',round(float(np.abs(dc).max()),2))
p=np.cumsum(rng.exponential(size=N)); dp=p-np.arange(1,N+1)*p[-1]/N; print('Poisson max drift:',round(float(np.abs(dp).max()),2))
# box counting of leading lines
from PIL import Image, ImageDraw
from scipy.spatial import Voronoi
def boxdim(gaps,S=2048):
    a=np.cumsum(gaps*g['GA']); r=np.sqrt(np.arange(1,len(gaps)+1)); P=np.c_[r*np.cos(a),r*np.sin(a)]; R=np.sqrt(len(gaps))
    vor=Voronoi(P); img=Image.new('1',(S,S),0); dr=ImageDraw.Draw(img); sc=S/2/R
    for (i,j) in vor.ridge_vertices:
        if i<0 or j<0: continue
        A,B=vor.vertices[i],vor.vertices[j]
        if np.hypot(*A)>R or np.hypot(*B)>R: continue
        dr.line([(S/2+A[0]*sc,S/2+A[1]*sc),(S/2+B[0]*sc,S/2+B[1]*sc)],fill=1,width=1)
    M=np.array(img,dtype=bool); sizes=[4,8,16,32,64]; cnt=[]
    for s in sizes:
        k=S//s; cnt.append(M[:k*s,:k*s].reshape(k,s,k,s).any(axis=(1,3)).sum())
    return float(-np.polyfit(np.log(sizes),np.log(cnt),1)[0])
bd={'real':boxdim(real),'sunflower':boxdim(np.ones(N)),'cue':float(np.mean([boxdim(cue_gaps(N)) for _ in range(5)])),'poisson':float(np.mean([boxdim(rng.exponential(size=N)) for _ in range(5)]))}
print('box-counting dimension of the leading (4-64 px):',{k:round(v,3) for k,v in bd.items()})
json.dump(dict(cue=out,boxdim=bd),open('experiments/glassgeom2.json','w'),indent=1)
