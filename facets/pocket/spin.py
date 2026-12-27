import numpy as np, json
def primes(L):
    s=np.ones(L+1,bool); s[:2]=False
    for i in range(2,int(L**.5)+1):
        if s[i]: s[i*i::i]=False
    return np.flatnonzero(s)
x=10**8; X2=2*x; z=585; P=primes(X2//z+2); sp=P[(P>=5)&(P<=z)]; mid=P[P>z]
lo=x-4; sv=np.ones(X2+8-lo,bool)
for p in sp: sv[((lo+p-1)//p)*p-lo::p]=False
c=float(np.prod((sp-2)/(sp-1)))
A=[];N=[]
for a in mid[mid*mid<=X2]:
    b=mid[(mid>=a)&(mid*a>=x)&(mid*a<=X2)]
    if len(b): A.append(np.full(len(b),a)); N.append(a*b)
A=np.concatenate(A).astype(float); N=np.concatenate(N); low=N%6==5
y=sv[np.where(low,N+2,N-2)-lo].astype(float)/c
R=np.abs(np.log(A)-np.log(np.sqrt(X2)))/(np.log(np.sqrt(X2))-np.log(z)); R=np.clip(R,0,1)
X=np.c_[np.ones_like(R),R]; coef,*_=np.linalg.lstsq(X,y,rcond=None); resid=y-X@coef
cov=np.linalg.inv(X.T@X)*resid.var(); se=np.sqrt(np.diag(cov))
edges=np.linspace(1,0,21); fly=[]; cum_s=0; cum_n=0
for i in range(20):
    k=(R<=edges[i])&(R>edges[i+1]) if i<19 else (R<=edges[i])
    cum_s+=y[k].sum(); cum_n+=k.sum(); fly.append(dict(r=float(edges[i+1]),shell=float(y[k].mean()) if k.sum() else None,n=int(k.sum()),flywheel=float(cum_s/cum_n)))
centre=y[R<0.1].mean(); centre_se=y[R<0.1].std()/np.sqrt((R<0.1).sum())
res=dict(products=len(y),p0=float(coef[0]),w=float(coef[1]),w_se=float(se[1]),w_z=float(coef[1]/se[1]),flywheel=fly,centre_value=float(centre),centre_se=float(centre_se),final_flywheel=fly[-1]['flywheel'])
print({k:v for k,v in res.items() if k!='flywheel'})
for f in fly: print('  r>%.2f  shell %.4f  flywheel %.5f  n %d'%(f['r'],f['shell'] or 0,f['flywheel'],f['n']))
json.dump(res,open('experiments/spin.json','w'),indent=1)
