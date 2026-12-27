import numpy as np, json
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
x=10**8; X2=2*x; z=585; P=primes(X2//z+2); sp=P[(P>=5)&(P<=z)]; mid=P[P>z]
N=[]
for a in mid[mid*mid<=X2]:
    b=mid[(mid>=a)&(mid*a>=x)&(mid*a<=X2)]
    if len(b): N.append(a*b)
N=np.concatenate(N); low=N%6==5   # partner n+2 dies if n = -2 mod p ; partner n-2 dies if n = 2 mod p
S=1031747; Bv=658688; rstar=S/Bv
rows=[]; logsurv=0.0
for p in sp:
    r=N%p; forb=np.where(low,r==p-2,r==2); f=forb.mean(); e=1/(p-1); se=np.sqrt(e*(1-e)/len(N))
    rows.append(dict(p=int(p),freq=float(f),expected=e,ratio=float(f/e),z=float((f-e)/se))); logsurv+=np.log(1-f)
lo=x-4; sv=np.ones(X2+8-lo,bool)
for p in sp: sv[((lo+p-1)//p)*p-lo::p]=False
part=np.where(low,N+2,N-2); obs=float(sv[part-lo].mean())
indep=float(np.exp(logsurv)); c=float(np.prod((sp-2)/(sp-1)))
zs=np.array([r['z'] for r in rows])
res=dict(products=len(N),r_star=rstar,cheapest_single_prime_crack='avoid -2 completely at 5 and 7 (x1.6)',
 freq_at_5=rows[0]['freq'],freq_at_7=rows[1]['freq'],max_abs_z=float(np.abs(zs).max()),at_p=int(rows[int(np.abs(zs).argmax())]['p']),n_primes=len(rows),
 primes_with_absz_over_3=int((np.abs(zs)>3).sum()),observed_survival=obs,product_of_measured_marginals=indep,uniform_c=c,obs_over_indep=obs/indep,needed_survival_if_twins_stop=obs*rstar)
print(res); json.dump(dict(summary=res,primes=rows),open('experiments/fakecrack.json','w'),indent=1)
