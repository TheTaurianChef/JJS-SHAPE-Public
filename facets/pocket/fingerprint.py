import numpy as np, json
from scipy.linalg import eigh_tridiagonal
Z=np.sort(np.load('facets/halo/zeta_zeros_20000.npy'))[:20000]; T=Z[-1]
th=lambda x: x/2*np.log(x/(2*np.pi))-x/2-np.pi/8+1/(48*x)
Nsm=lambda x: th(x)/np.pi+1
grid=np.linspace(10,T*1.01,400000); Ng=Nsm(grid)
def gue_fake(seed):
    r=np.random.default_rng(seed); out=[]; n=2000; k0=0
    while sum(len(o) for o in out)<len(Z)+10:
        d=r.normal(size=n)*np.sqrt(2); e=np.sqrt(r.chisquare(2*np.arange(n-1,0,-1)))
        ev=eigh_tridiagonal(d,e,eigvals_only=True)/np.sqrt(8*n)  # semicircle on [-1,1]
        a=np.clip(ev,-1,1); F=n*(0.5+(a*np.sqrt(1-a*a)+np.arcsin(a))/np.pi)  # unfold semicircle on [-1,1]
        m=(F>n*0.25)&(F<n*0.75); out.append(np.sort(F[m])-n*0.25+k0); k0+=n*0.5
    u=np.concatenate(out)[:len(Z)]+(Nsm(Z[0])-1)+0.5
    return np.interp(u,Ng,grid)
w=lambda g: np.cos(np.pi*g/(2*T))**2
X=12000; n=np.arange(2,X+45,dtype=float); ln=np.log(n)
def dens(g):
    s=np.zeros(len(n)); ww=w(g)
    for i in range(0,len(g),500): s+=(ww[i:i+500,None]*np.cos(np.outer(g[i:i+500],ln))).sum(0)
    return 1-2*s/np.sqrt(n)
C2=0.6601618
def HL(h):
    v=2*C2; m=h
    while m%2==0: m//=2
    p=3
    while p<=m:
        if m%p==0:
            v*=(p-1)/(p-2)
            while m%p==0: m//=p
        p+=2
    return v
H=np.arange(2,42,2); hl=np.array([HL(h) for h in H])
def score(D,lo,hi):
    D=D-D.mean(); idx=(n>=lo)&(n<=hi); i=np.flatnonzero(idx)
    c=np.array([np.dot(D[i],D[i+h]) for h in H]); return float(np.corrcoef(c,hl)[0,1]),c
res={}
sets={'real zeros':Z,'real zeros, 1% jitter':Z+np.random.default_rng(1).normal(0,0.01*2*np.pi/np.log(Z/(2*np.pi)),len(Z))}
for s in range(3): sets[f'GUE fake {s+1}']=gue_fake(s)
for k,g in sets.items():
    D=dens(g); res[k]={}
    for lo,hi in [(100,3000),(3000,6000),(6000,12000)]:
        r,c=score(D,lo,hi); res[k][f'{lo}-{hi}']=r
    print(f'{k:24s}',' '.join(f'{v:+.3f}' for v in res[k].values()),flush=True)
    if k=='real zeros': np.save('experiments/fingerprint_real_c.npy',score(D,100,3000)[1])
json.dump(res,open('experiments/fingerprint.json','w'),indent=1)
