import numpy as np, json
r_=json.load(open('experiments/survshare.json'))
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
res={}
for k,z in [(7,271),(8,585)]:
    x=10**k; X2=2*x; P=primes(X2//z+2); sp=P[(P>=5)&(P<=z)]; mid=P[P>z]
    c=float(np.prod((sp-2)/(sp-1)))*{7:1.0070,8:1.0068}[k]
    A=[];N=[]
    for a in mid[mid*mid<=X2]:
        b=mid[(mid>=a)&(mid*a>=x)&(mid*a<=X2)]
        if len(b): A.append(np.full(len(b),a)); N.append(a*b)
    A=np.concatenate(A).astype(float); N=np.concatenate(N); low=N%6==5
    inwin=np.where(low,(N+1>=x)&(N+1<X2),(N-1>=x)&(N-1<X2)); A=A[inwin]
    R=np.clip(np.abs(np.log(A)-np.log(np.sqrt(X2)))/(np.log(np.sqrt(X2))-np.log(z)),0,1)
    S=r_[str(k)]['survivor_pairs']; T=r_[str(k)]['twins']; rows=[]; best=None
    for r0 in np.linspace(0,1,101):
        band=R<r0; nb=int(band.sum()); ctrl=int((~band).sum())
        low_bound=S-c*ctrl-nb
        rows.append(dict(r0=float(r0),band_share=nb/len(R),lower_bound=float(low_bound)))
        if low_bound>0: best=(float(r0),nb/len(R),float(low_bound))
    res[k]=dict(S=S,twins=T,products=int(len(R)),widest_band_r0=best[0],widest_band_share=best[1],bound_at_widest=best[2],
               multiplier_worst_vs_real=1/c,rows=rows)
    print(k,{a:v for a,v in res[k].items() if a!='rows'})
json.dump(res,open('experiments/multiplier.json','w'),indent=1)
