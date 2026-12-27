import numpy as np, json
from scipy.special import expi
li=lambda v: expi(np.log(v))
t=json.load(open('experiments/tensor2.json')); r=json.load(open('experiments/survshare.json'))
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
res={}
for k in range(5,10):
    x=10**k; X2=2*x; z=r[str(k)]['z']; S=r[str(k)]['survivor_pairs']; T=r[str(k)]['twins']
    n=np.linspace(x,X2,4001); u=np.log(n)/np.log(z); bf=float(np.mean(np.exp(0.5772156649)*(1+np.log(u-1))/u))
    pz=primes(z); pz=pz[pz>=5]; c=float(np.prod((pz-2)/(pz-1)))*bf
    Np=t[str(k)]['products_smooth']; q=Np/(Np+li(X2)-li(x)); Bp=Np*c-0.5*Np*c*q; Tp=S-Bp
    res[k]=dict(buchstab=bf,twins=T,forecast=float(Tp),err=float(Tp/T-1),err_without=t[str(k)]['twin_err'])
    print(k,{a:round(b,5) for a,b in res[k].items()})
json.dump(res,open('experiments/selfmomentum.json','w'),indent=1)
