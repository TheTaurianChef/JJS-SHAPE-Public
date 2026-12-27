import numpy as np, json
from scipy.special import expi
r=json.load(open('experiments/survshare.json'))
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
li=lambda v: expi(np.log(v)); res={}
for k in range(5,9):
    x=10**k; X2=2*x; z=r[str(k)]['z']; S=r[str(k)]['survivor_pairs']; T=r[str(k)]['twins']; B=S-T
    P=primes(X2//z+2); mid=P[P>z]
    prods=[]
    for a in mid[mid*mid<=X2+1]:
        b=mid[(mid>=a)&(mid*a>=x-1)&(mid*a<=X2+1)]; prods.append(a*b)
    n=np.concatenate(prods); n=n[(n%6==1)|(n%6==5)]
    lowmem=n[n%6==5]; upmem=n[n%6==1]
    lowmem=lowmem[(lowmem+1>=x)&(lowmem+1<X2)]; upmem=upmem[(upmem-1>=x)&(upmem-1<X2)]
    Np=len(lowmem)+len(upmem)
    pz=primes(z); pz=pz[pz>=5]; c=float(np.prod((pz-2)/(pz-1)))
    nprimes_spokes=li(X2)-li(x)
    q=Np/(Np+nprimes_spokes)   # chance a surviving single is a product
    Bpred=Np*c - 0.5*Np*c*q    # both-product pairs counted twice: subtract once (each such pair appears twice in Np*c... /2 per appearance)
    Tpred=S-Bpred
    res[k]=dict(z=z,S=S,true_twins=T,true_B=B,products=Np,c=c,B_pred=float(Bpred),T_pred=float(Tpred),B_err=float(Bpred/B-1),T_err=float(Tpred/T-1))
    print(k,{q2:(round(v,4) if isinstance(v,float) else v) for q2,v in res[k].items()},flush=True)
json.dump(res,open('experiments/bilinear.json','w'),indent=1)
