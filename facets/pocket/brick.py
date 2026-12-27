import numpy as np, json
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
res={}
for x,z in [(10**7,271),(10**8,585)]:
    X2=2*x; P=primes(X2//z+2); sp=P[(P>=5)&(P<=z)]; mid=P[P>z]
    lo=x-4; sv=np.ones(X2+8-lo,bool)
    for p in sp: sv[((lo+p-1)//p)*p-lo::p]=False
    c=float(np.prod((sp-2)/(sp-1)))
    A=[];N=[]
    for a in mid[mid*mid<=X2]:
        b=mid[(mid>=a)&(mid*a>=x)&(mid*a<=X2)]
        if len(b): A.append(np.full(len(b),a)); N.append(a*b)
    A=np.concatenate(A); N=np.concatenate(N)
    part=np.where(N%6==5,N+2,N-2); surv=sv[part-lo]
    edges=np.logspace(np.log10(z),np.log10(np.sqrt(X2))+1e-9,11); sh=[]
    for i in range(10):
        k=(A>=edges[i])&(A<edges[i+1]); n=int(k.sum())
        if n==0: continue
        rate=surv[k].mean(); se=np.sqrt(c*(1-c)/n)
        sh.append(dict(a_from=int(edges[i]),a_to=int(edges[i+1]),products=n,ratio=float(rate/c),zscore=float((rate-c)/se)))
    tot=dict(products=len(N),ratio=float(surv.mean()/c),zscore=float((surv.mean()-c)/np.sqrt(c*(1-c)/len(N))))
    res[x]=dict(c=c,overall=tot,shells=sh)
    print(x,'c=%.4f'%c,tot)
    for s in sh: print('   a %6d-%6d  n=%8d  ratio %.4f  z %+.2f'%(s['a_from'],s['a_to'],s['products'],s['ratio'],s['zscore']))
json.dump({str(k):v for k,v in res.items()},open('experiments/brick.json','w'),indent=1)
