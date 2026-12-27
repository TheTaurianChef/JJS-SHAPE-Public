import numpy as np, json, time
def basep(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
res={}
for k in range(4,10):
    x=10**k; X2=2*x; z=int(round(X2**(1/3))); full=basep(int(X2**.5)+2); bz=full[(full>=5)&(full<=z)]
    surv=0; tw=0; seg=10**7; t0=time.time()
    for lo in range(x-2,X2+2,seg):
        hi=min(lo+seg+4,X2+4)
        isp=np.ones(hi-lo,bool); sv=np.ones(hi-lo,bool)
        for p in full:
            st=max(p*p,((lo+p-1)//p)*p)
            if st<hi: isp[st-lo::p]=False
            if 5<=p<=z:
                st2=((lo+p-1)//p)*p
                if st2<hi: sv[st2-lo::p]=False
        n0=lo; m=np.arange(((n0+1+5)//6)*6, hi-1, 6); m=m[(m>=x)&(m<X2)&(m<lo+seg)]
        a=m-1-lo; b=m+1-lo
        S=sv[a]&sv[b]; T=isp[a]&isp[b]
        surv+=int(S.sum()); tw+=int(T.sum())
    res[k]=dict(z=z,survivor_pairs=surv,twins=tw,share=tw/surv)
    print(k,res[k],'%.1fs'%(time.time()-t0),flush=True)
json.dump(res,open('experiments/survshare.json','w'),indent=1)
