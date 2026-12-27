import numpy as np, json
src=open('experiments/twinstop.py').read()
exec(src.split("qs=[p+2")[0])
X=200000
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>2000)&(Z<20000)]
r9=np.random.default_rng(9); zz=np.sort(r9.choice(Z,1500,replace=False)); TT=r9.uniform(2000,20000,3000)
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def S(t,pr):
    pr=pr[pr<=X]; w=np.log(pr)/np.sqrt(pr); ln=np.log(pr)
    return np.array([(w*np.cos(tt*ln)).sum() for tt in t])
def slide(sel):
    f=s[:X+200].copy(); f[sel]=False; d=[]
    for q in sel:
        k=1
        while True:
            r=q+6*k
            if not f[r] and not f[r-2] and not f[r+2] and not s[r]: f[r]=True; d.append(6*k); break
            k+=1
    return np.flatnonzero(f[:X+1]),d
Pr=P[P<=X]; base=auc(S(zz,Pr),S(TT,Pr)); res={'real':base}
rng=np.random.default_rng(3)
for n0 in [10**4,3*10**4,10**5]:
    tw=np.array([p+2 for p in Pr if p>n0 and p+2<=X and s[p+2]])
    Ft,_=slide(tw); a=auc(S(zz,Ft),S(TT,Ft))
    lone=np.array([p for p in Pr if p>n0 and p+6<X and not s[p-2] and not s[p+2]])
    ctrl=[]
    for k in range(3):
        Fc,_=slide(np.sort(rng.choice(lone,len(tw),replace=False))); ctrl.append(auc(S(zz,Fc),S(TT,Fc)))
    res[n0]=dict(n=len(tw),twins=a,random=float(np.mean(ctrl)))
    print(n0,len(tw),'drop twins %.4f'%(base-a),'drop random %.4f'%(base-np.mean(ctrl)),flush=True)
json.dump({str(k):v for k,v in res.items()},open('experiments/twinstop2.json','w'),indent=1)
