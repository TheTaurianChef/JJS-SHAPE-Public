"""Protein vibration modes (ANM elastic network, C-alpha, 15 A) vs the zeta zeros' gaps (Jason: folding proteins)."""
import numpy as np, gzip, glob, json, sys, math
from math import pi
from scipy.special import gamma as G
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(11)
def ca(path):
    op=gzip.open if path.endswith('.gz') else open
    xyz=[];seen=set()
    for l in op(path,'rt'):
        if l.startswith('ENDMDL'): break
        if l.startswith('ATOM') and l[12:16].strip()=='CA' and l[16] in ' A':
            key=(l[21],l[22:27])
            if key in seen: continue
            seen.add(key); xyz.append([float(l[30:38]),float(l[38:46]),float(l[46:54])])
    return np.array(xyz)
def anm(X,rc=15.0):
    n=len(X); H=np.zeros((3*n,3*n))
    for i in range(n):
        d=X-X[i]; r2=(d*d).sum(1); js=np.nonzero((r2<rc*rc)&(r2>0))[0]
        for j in js:
            if j<=i: continue
            b=-np.outer(d[j],d[j])/r2[j]
            H[3*i:3*i+3,3*j:3*j+3]=b; H[3*j:3*j+3,3*i:3*i+3]=b
            H[3*i:3*i+3,3*i:3*i+3]-=b; H[3*j:3*j+3,3*j:3*j+3]-=b
    return np.linalg.eigvalsh(H)[6:]
def unfold(ev,trim=0.1,deg=9):
    ev=np.sort(ev); n=len(ev); idx=np.arange(n)
    x=(ev-ev.min())/(ev.max()-ev.min()); c=np.polyval(np.polyfit(x,idx,deg),x)
    lo,hi=int(trim*n),int((1-trim)*n); s=np.diff(c[lo:hi]); return s/s.mean()
def brody(s):
    def nll(b):
        a=G((b+2)/(b+1))**(b+1); return -np.sum(np.log((b+1)*a*s**b+1e-300)-a*s**(b+1))
    return minimize_scalar(nll,bounds=(0,1.5),method='bounded').x
def wig(beta):
    from scipy.integrate import quad
    if beta==1: f=lambda x: pi/2*x*np.exp(-pi*x*x/4)
    else: f=lambda x: 32/pi**2*x*x*np.exp(-4*x*x/pi)
    xs=np.linspace(0,5,2001); F=np.concatenate([[0],np.cumsum((f(xs[1:])+f(xs[:-1]))/2*np.diff(xs))]); return xs,F
def ks(s,beta):
    xs,F=wig(beta); s=np.sort(s); emp=np.arange(1,len(s)+1)/len(s); return float(np.max(np.abs(np.interp(s,xs,F)-emp)))
def stats(s):
    return dict(n=int(len(s)),small=float((s<0.25).mean()),var=float(s.var()),brody=float(brody(s)),ks_goe=ks(s,1),ks_gue=ks(s,2))
files=sorted(glob.glob('/tmp/prot/mdanalysistests-2.11.0/MDAnalysisTests/data/dssp/*.pdb.gz'))+['/tmp/prot/mdanalysistests-2.11.0/MDAnalysisTests/data/adk_open.pdb']
P=[];per=[]
for f in files:
    X=ca(f)
    if len(X)<60 or len(X)>700: continue
    s=unfold(anm(X)); P.append(s); per.append((f.split('/')[-1],len(X),float((s<0.25).mean()),float(s.var())))
prot=np.concatenate(P)
# references with the same unfolding
goe=[];pois=[]
for k in range(20):
    A=rng.normal(size=(400,400)); goe.append(unfold(np.linalg.eigvalsh((A+A.T)/2)))
    pois.append(unfold(np.cumsum(rng.exponential(size=400))))
from math import e
z=np.load('/home/claude/jjs-shape/data/zeros1500.npy'); z=z[z>14]
u=z/(2*pi)*np.log(z/(2*pi*e))+7/8; zg=np.diff(u); zg/=zg.mean()
res=dict(proteins=stats(prot),goe=stats(np.concatenate(goe)),zeros=stats(zg),poisson=stats(np.concatenate(pois)),n_proteins=len(P),per=per)
for k in ('zeros','goe','proteins','poisson'): print(k,{a:(round(b,3) if isinstance(b,float) else b) for a,b in res[k].items()})
print('proteins:',len(P),'sizes',min(p[1] for p in per),'-',max(p[1] for p in per))
print('per-protein small-gap share range',round(min(p[2] for p in per),3),round(max(p[2] for p in per),3))
json.dump(res,open('/home/claude/jjs-shape/experiments/proteins.json','w'),indent=1)
np.save('/tmp/prot/protgaps.npy',prot)
