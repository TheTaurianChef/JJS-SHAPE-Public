import numpy as np, json, time
N=10**9; seg=10**7; base=np.ones(31700,bool); base[:2]=False
for i in range(2,180):
    if base[i]: base[i*i::i]=False
bp=np.flatnonzero(base); mids=[]
for lo in range(0,N,seg):
    hi=lo+seg+2; s=np.ones(hi-lo,bool)
    if lo==0: s[:2]=False
    for p in bp:
        st=max(p*p,((lo+p-1)//p)*p)
        if st<hi: s[st-lo::p]=False
    mids.append(np.flatnonzero(s[:seg]&s[2:seg+2])+lo+1)
M=np.concatenate(mids); C2=0.6601618
g=np.diff(M); at=M[:-1]
res={'twins':int(len(M)),'decades':{}}
for k in range(3,10):
    sel=(at>=10**(k-1))&(at<10**k)
    if not sel.any(): continue
    n=np.sqrt(10**(k-1)*10**k); hl=np.log(n)**2/(2*C2)
    upto=at<10**k; rec=int(g[upto].max()); where=int(at[upto][g[upto].argmax()])
    cnt=int(upto.sum()); fc=np.log(where)**2/(2*C2)*np.log(cnt)
    res['decades'][k]=dict(mean_gap=float(g[sel].mean()),hl_mean=float(hl),mean_ratio=float(g[sel].mean()/hl),record_gap=rec,record_after=where-1,poisson_forecast=float(fc),record_ratio=float(rec/fc))
    print(k,res['decades'][k],flush=True)
ps=[5,7,11,13,17,19,23,29,31,37]; kk=[]
for p in ps:
    m=int(M[np.searchsorted(M,p+2)]); kk.append((p,m-1,m+1,(p*p-4)*(m*m-1)))
res['k_first']=kk; print(kk)
json.dump(res,open('experiments/twingaps.json','w'),indent=1)
