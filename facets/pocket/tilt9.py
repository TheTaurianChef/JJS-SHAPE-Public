import numpy as np, json, time
t0=time.time(); x=10**9; X2=2*x; C2=0.6601618
L=int(X2**0.5)+2; sv=np.ones(X2//1000+1,bool); sv[:2]=False
for i in range(2,int(len(sv)**.5)+1):
    if sv[i]: sv[i*i::i]=False
P=np.flatnonzero(sv)   # primes up to 2x10^6
small=P[P<=L]
A=[];B=[]
for a in P[(P>=5)&(P*P<=X2)]:
    if a<1000: continue
    b=P[(P>=a)&(P*a>=x)&(P*a<=X2)]
    if len(b)==0: continue
    tau=np.log(b/a)/np.log(a*b.astype(float)); k=tau<0.3
    A.append(np.full(k.sum(),a)); B.append(b[k])
A=np.concatenate(A).astype(np.int64); B=np.concatenate(B).astype(np.int64); N=A*B; M=N+2
order=np.argsort(M); Ms=M[order]; isp=np.zeros(len(M),bool)
seg=10**7
for lo in range(x,X2+3,seg):
    hi=min(lo+seg,X2+3); s=np.ones(hi-lo,bool)
    for p in small:
        st=((lo+p-1)//p)*p
        s[st-lo::p]=False
    i0,i1=np.searchsorted(Ms,lo),np.searchsorted(Ms,hi)
    isp[order[i0:i1]]=s[Ms[i0:i1]-lo]
print('products',len(N),'%.0fs'%(time.time()-t0),flush=True)
T=np.log(B/A)/np.log(N.astype(float))
F=2*C2*(A-1)/(A-2)*np.where(B==A,1.0,(B-1)/(B-2))/np.log(M.astype(float))
edges=[0,0.02,0.05,0.1,0.15,0.2,0.3]; rows=[]
for i in range(len(edges)-1):
    k=(T>=edges[i])&(T<edges[i+1]); h=isp[k].sum(); f=F[k].sum()
    rows.append(dict(tau_from=edges[i],tau_to=edges[i+1],products=int(k.sum()),heart=int(h),feather=float(f),ratio=float(h/f),se=float(np.sqrt(f)/f)))
    print(rows[-1],flush=True)
ref=(T>=0.1)&(T<0.3); rref=isp[ref].sum()/F[ref].sum(); sref=np.sqrt(F[ref].sum())/F[ref].sum()
b0=rows[0]; z=(b0['ratio']-rref)/np.hypot(b0['se'],sref)
res=dict(rows=rows,tilted_reference=float(rref),tilted_se=float(sref),balanced=b0['ratio'],balanced_se=b0['se'],z=float(z))
print('reference %.4f +- %.4f   balanced %.4f +- %.4f   z %.2f'%(rref,sref,b0['ratio'],b0['se'],z))
json.dump(res,open('experiments/tilt9.json','w'),indent=1)
