import numpy as np, json
from scipy.special import expi
from scipy.integrate import quad
li=lambda v: expi(np.log(v))
r=json.load(open('experiments/survshare.json'))
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
res={}
for k in range(5,10):
    x=10**k; X2=2*x; z=r[str(k)]['z']; S=r[str(k)]['survivor_pairs']; T=r[str(k)]['twins']
    def B12(a): return max(a,x/a),X2/a
    cnt=quad(lambda a:(li(B12(a)[1])-li(B12(a)[0]))/np.log(a),z,np.sqrt(X2),limit=200)[0]
    tot=quad(lambda a:(a*(li(B12(a)[1])-li(B12(a)[0]))+li(B12(a)[1]**2)-li(B12(a)[0]**2))/np.log(a),z,np.sqrt(X2),limit=200)[0]
    ex_cnt=None; ex_tot=None
    if k<=8:
        P=primes(X2//z+2); mid=P[P>z]; c_=0; t_=0
        for a in mid[mid*mid<=X2]:
            b=mid[(mid>=a)&(mid*a>=x)&(mid*a<=X2)]; c_+=len(b); t_+=int(a)*len(b)+int(b.sum())
        ex_cnt,ex_tot=c_,t_
    pz=primes(z); pz=pz[pz>=5]; c=float(np.prod((pz-2)/(pz-1)))
    Np=cnt; q=Np/(Np+li(X2)-li(x)); Bp=Np*c-0.5*Np*c*q; Tp=S-Bp
    res[k]=dict(products_smooth=cnt,products_exact=ex_cnt,deriv_total_smooth=tot,deriv_total_exact=ex_tot,
       count_err=(cnt/ex_cnt-1) if ex_cnt else None,total_err=(tot/ex_tot-1) if ex_tot else None,twins=T,twins_forecast=Tp,twin_err=Tp/T-1)
    print(k,{a:(round(b,4) if isinstance(b,float) else b) for a,b in res[k].items()},flush=True)
json.dump(res,open('experiments/tensor2.json','w'),indent=1)
