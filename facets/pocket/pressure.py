import numpy as np, json
from scipy.special import expi
li=lambda v: expi(np.log(v))
r=json.load(open('experiments/survshare.json'))
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
res={}
for k,z in [(7,271),(8,585)]:
    x=10**k; X2=2*x; P=primes(X2//z+2); sp=P[(P>=5)&(P<=z)]; mid=P[P>z]
    lo=x-4; sv=np.ones(X2+8-lo,bool)
    for p in sp: sv[((lo+p-1)//p)*p-lo::p]=False
    c=float(np.prod((sp-2)/(sp-1)))
    A=[];N=[]
    for a in mid[mid*mid<=X2]:
        b=mid[(mid>=a)&(mid*a>=x)&(mid*a<=X2)]
        if len(b): A.append(np.full(len(b),a)); N.append(a*b)
    A=np.concatenate(A); N=np.concatenate(N); low=N%6==5
    part=np.where(low,N+2,N-2); surv=sv[part-lo]
    lop=A<x**0.4; bal=A>x**0.45
    pressure=surv[lop].mean()/c
    pred_bal=c*pressure; act_bal=surv[bal].mean(); se=np.sqrt(pred_bal*(1-pred_bal)/bal.sum())
    # twin forecast with pressed rate (exact product list for windowing as in bilinear.py)
    inwin=np.where(low,(N+1>=x)&(N+1<X2),(N-1>=x)&(N-1<X2)); Np=int(inwin.sum())
    S=r[str(k)]['survivor_pairs']; T=r[str(k)]['twins']
    q=Np/(Np+li(X2)-li(x)); cp=c*pressure
    Bp=Np*cp-0.5*Np*cp*q; Tp=S-Bp
    Bp0=Np*c-0.5*Np*c*q
    res[k]=dict(pressure_from_lopsided=float(pressure),lopsided_products=int(lop.sum()),balanced_products=int(bal.sum()),
      balanced_actual_over_c=float(act_bal/c),balanced_z_vs_pressed=float((act_bal-pred_bal)/se),
      twins=T,twins_pred_pressed=float(Tp),err_pressed=float(Tp/T-1),twins_pred_no_pressure=float(S-Bp0),err_no_pressure=float((S-Bp0)/T-1))
    print(k,{a:(round(b,5) if isinstance(b,float) else b) for a,b in res[k].items()},flush=True)
json.dump(res,open('experiments/pressure.json','w'),indent=1)
