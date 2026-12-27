import numpy as np, json, time
C2=0.6601618
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
res={}
for x in (4*10**6,4*10**7,4*10**8,10**9):
    t0=time.time(); lo=int(np.sqrt(x)/2); hi=int(2*np.sqrt(x)); bp=primes(hi+2)
    P=bp[(bp>=lo)&(bp<=hi)]; n=len(P)
    Nn=(P[:,None].astype(np.int64)*P[None,:]); M=(Nn+2).ravel()
    order=np.argsort(M); Ms=M[order]; isp=np.zeros(len(M),bool); seg=10**7
    for a0 in range(int(Ms[0]),int(Ms[-1])+1,seg):
        b0=min(a0+seg,int(Ms[-1])+1); i0,i1=np.searchsorted(Ms,a0),np.searchsorted(Ms,b0)
        if i1==i0: continue
        s=np.ones(b0-a0,bool)
        for p in bp:
            if p*p>=b0: break
            st=max(p*p,((a0+p-1)//p)*p); s[st-a0::p]=False
        isp[order[i0:i1]]=s[Ms[i0:i1]-a0]
    heart=isp.reshape(n,n).astype(float)
    small=[p for p in bp if 3<=p<=50]; head=np.prod([p*(p-2)/(p-1)**2 for p in small])
    cond=np.full(Nn.shape,2*C2/head)
    for p in small: cond*=np.where((Nn+2)%p==0,0.0,p/(p-1))
    A=P[:,None].astype(float); B=P[None,:].astype(float)
    feather=cond*((A-1)/(A-2))*((B-1)/(B-2))/np.log(Nn+2.0)
    rng=np.random.default_rng(1); rt=[]
    for k in range(3):
        R=(rng.random(Nn.shape)<np.clip(feather,0,1)).astype(float); R=np.triu(R)+np.triu(R,1).T
        rt.append(float(np.linalg.eigvalsh(R-feather)[-1]))
    T=float(np.mean(rt)+3*np.std(rt))
    def arm(M):
        e=np.linalg.eigvalsh(M); over=np.abs(e)>T
        return float(np.max(np.abs(e[over])-T)) if over.any() else 0.0, int(over.sum())
    real=arm(heart-feather); t10=arm(heart-feather*0.9); t57=arm(heart-feather*0.43)
    res[x]=dict(primes=int(n),trigger=T,real_pull=real[0],real_notes_grabbed=real[1],tip10_pull=t10[0],tip10_notes=t10[1],tip57_pull=t57[0],tip57_notes=t57[1],seconds=round(time.time()-t0))
    print(x,res[x],flush=True)
json.dump({str(k):v for k,v in res.items()},open('experiments/arm.json','w'),indent=1)
