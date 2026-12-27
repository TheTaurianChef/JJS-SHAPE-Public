"""Fresh pre-registered test of 'primes with a close partner hear the zeros better' + three WHY tests.
Plan: notes/2026-12-26-twins-fresh.md. Primes 30,000..1,000,000 (new); zeros 2,000..20,000 (A) and the high blocks (B)."""
import numpy as np, gzip, json, time
rng=np.random.default_rng(2026)
LO,HI=30000,1_000_000
S=np.ones(HI+200,bool); S[:2]=0
for i in range(2,int((HI+200)**.5)+1):
    if S[i]: S[i*i::i]=0
allP=np.nonzero(S)[0]; P=allP[(allP>=LO)&(allP<=HI)]
P5=P[P%6==5]
twin_all=P5[S[P5+2]]; lone5=P5[~S[P5+2]&~S[P5-2]]
N=3000
twin=twin_all[np.round(np.linspace(0,len(twin_all)-1,N)).astype(int)]
def nearest(src,targets,key=None,tkey=None):
    used=np.zeros(len(src),bool); out=[]
    for i,p in enumerate(targets):
        free=np.nonzero(~used)[0]
        if key is not None:
            f2=free[key[free]==tkey[i]]
            if len(f2): free=f2
        j=free[np.argmin(np.abs(src[free]-p))]; used[j]=True; out.append(src[j])
    return np.array(out)
lonely=nearest(lone5,twin)
# local density: other primes within +-50, not counting p, p-2, p+2
def dens(ps): return np.array([S[p-50:p+51].sum()-1-S[p-2]-S[p+2] for p in ps])
dtw,dlo=dens(twin),dens(lone5)
lonely_d=nearest(lone5,twin,key=dlo,tkey=dtw)
randoms=[]
for k in range(40):
    idx=np.searchsorted(P5,twin); idx=np.clip(idx+rng.integers(-6,7,N),0,len(P5)-1); randoms.append(P5[idx])
def sums(t,sets):
    """sets: list of prime arrays -> matrix (len(t), len(sets)) of wheel sums."""
    U=np.unique(np.concatenate(sets)); pos={p:i for i,p in enumerate(U)}
    M=np.zeros((len(U),len(sets)))
    for k,s in enumerate(sets):
        for p in s: M[pos[p],k]+=np.log(p)*p**-0.5
    L=np.log(U.astype(float)); out=np.zeros((len(t),len(sets)))
    for a in range(0,len(t),250):
        out[a:a+250]=np.cos(np.outer(t[a:a+250],L))@M
    return out
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
R={'n':N,'twin_mean':float(twin.mean()),'lonely_mean':float(lonely.mean()),
   'density_twin_mean':float(dtw.mean()),'density_lonely_mean':float(dens(lonely).mean()),'density_lonely_d_mean':float(dens(lonely_d).mean())}
t0=time.time()
# ---- A: zeros 2,000..20,000
z=np.load('facets/halo/zeta_zeros_20000.npy'); zA=z[(z>=2000)&(z<=20000)]
TA=rng.uniform(2000,20000,15000)
sets=[twin,lonely,lonely_d]+randoms
WA=sums(np.r_[zA,TA],sets); nz=len(zA)
aA=[auc(WA[:nz,k],WA[nz:,k]) for k in range(len(sets))]
R['A']=dict(zeros=int(nz),twin=aA[0],lonely=aA[1],lonely_density_matched=aA[2],random_mean=float(np.mean(aA[3:])),random_sd=float(np.std(aA[3:])))
R['A']['pass']=bool(aA[0]>aA[1] and aA[0]>R['A']['random_mean']+2*R['A']['random_sd'])
print('A',{k:(round(v,4) if isinstance(v,float) else v) for k,v in R['A'].items()},f'{time.time()-t0:.0f}s',flush=True)
# ---- B: high blocks
R['B']={}
for name in ('1e6','1e8','1e10'):
    zb=np.array([float(l.split()[0]) for l in gzip.open(f'data/highzeros/hz_{name}.txt.gz','rt')])
    Tb=rng.uniform(zb.min(),zb.max(),10000)
    Wb=sums(np.r_[zb,Tb],[twin,lonely,lonely_d]+randoms[:20]); n=len(zb)
    ab=[auc(Wb[:n,k],Wb[n:,k]) for k in range(Wb.shape[1])]
    R['B'][name]=dict(twin=ab[0],lonely=ab[1],lonely_density_matched=ab[2],random_mean=float(np.mean(ab[3:])),random_sd=float(np.std(ab[3:])))
    print('B',name,{k:round(v,4) for k,v in R['B'][name].items()},f'{time.time()-t0:.0f}s',flush=True)
R['B_pass']=bool(all(R['B'][b]['twin']>R['B'][b]['lonely'] for b in R['B']))
# ---- W2: partner at distance h (on A)
Ss={2:1.32,4:1.32,6:2.64,8:1.32,10:1.76,12:2.64,14:1.584,30:3.52}
base=P5[np.round(np.linspace(0,len(P5)-1,2000)).astype(int)]
hsets=[]
for h in Ss:
    has=P5[S[P5+h]|S[P5-h]]; hsets.append(nearest(has,base))
nohave=P5[~(S[P5+2]|S[P5-2]|S[P5+4]|S[P5-4]|S[P5+6]|S[P5-6])]; hsets.append(nearest(nohave,base))
Wh=sums(np.r_[zA,TA],hsets)
R['W2']={str(h):dict(S=Ss[h],auc=auc(Wh[:nz,k],Wh[nz:,k])) for k,h in enumerate(Ss)}
R['W2']['no partner within 6']=dict(auc=auc(Wh[:nz,-1],Wh[nz:,-1]))
print('W2',{h:round(v['auc'],4) for h,v in R['W2'].items()},flush=True)
au=[R['W2'][str(h)]['auc'] for h in Ss]; R['W2_spearman_vs_S']=float(np.corrcoef(np.argsort(np.argsort(au)),np.argsort(np.argsort(list(Ss.values()))))[0,1])
# ---- W3: correlation with the full prime sum (all primes up to 1e6) at random heights in A
full=allP[allP<=HI]
Wf=sums(TA,[full]).ravel()
R['W3']={}
for name,k in (('twin',0),('lonely',1),('lonely_density_matched',2)):
    R['W3'][name]=float(np.corrcoef(WA[nz:,k],Wf)[0,1])
R['W3']['random_mean']=float(np.mean([np.corrcoef(WA[nz:,k],Wf)[0,1] for k in range(3,len(sets))]))
Wfz=sums(zA,[full]).ravel(); R['W3']['full_sum_auc']=auc(Wfz,Wf)
print('W3',{k:round(v,4) for k,v in R['W3'].items()},f'{time.time()-t0:.0f}s')
print('densities: twin %.2f lonely %.2f lonely(density-matched) %.2f'%(R['density_twin_mean'],R['density_lonely_mean'],R['density_lonely_d_mean']))
json.dump(R,open('experiments/twins_fresh.json','w'),indent=1)
