import numpy as np, json
x=10**8; X2=2*x
s=np.ones(X2+3,bool); s[:2]=False; s[4::2]=False
for i in range(3,int((X2+3)**.5)+1,2):
    if s[i]: s[i*i::2*i]=False
P=np.flatnonzero(s[:X2//5+2]); C2=0.6601618
heart=[];feather=[];tau=[]
for a in P[(P>=5)&(P*P<=X2)]:
    b=P[(P>=a)&(P>=x//a)&(P<=X2//a)]; b=b[(a*b>=x)&(a*b<=X2)]
    if not len(b): continue
    n=a*b; h=s[n+2]
    fac=2*C2*(a-1)/(a-2)*np.where(b==a,1.0,(b-1)/(b-2))
    f=fac/np.log(n+2.0)
    heart.append(h); feather.append(f); tau.append(np.log(b/a)/np.log(n))
H=np.concatenate(heart).astype(float); F=np.concatenate(feather); T=np.concatenate(tau)
edges=np.r_[0,0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]; rows=[]
for i in range(len(edges)-1):
    k=(T>=edges[i])&(T<edges[i+1])
    if k.sum()==0: continue
    hr=H[k].sum(); fr=F[k].sum(); se=np.sqrt(fr)/fr
    rows.append(dict(tau_from=float(edges[i]),tau_to=float(edges[i+1]),products=int(k.sum()),heart=int(hr),feather=float(fr),ratio=float(hr/fr),se=float(se)))
tilted=[r for r in rows if r['tau_from']>=0.1]
tm=np.array([(r['tau_from']+r['tau_to'])/2 for r in tilted]); rr=np.array([r['ratio'] for r in tilted]); w=np.array([1/r['se']**2 for r in tilted])
A=np.c_[np.ones_like(tm),tm]; coef=np.linalg.solve((A*w[:,None]).T@A,(A*w[:,None]).T@rr); cov=np.linalg.inv((A*w[:,None]).T@A)
bal=rows[0]; extrap=coef[0]+coef[1]*0.01; ese=np.sqrt(cov[0,0])
res=dict(products=int(len(H)),rows=rows,fit_intercept=float(coef[0]),fit_slope=float(coef[1]),slope_se=float(np.sqrt(cov[1,1])),
  extrapolated_to_wall=float(extrap),extrap_se=float(ese),balanced_bin=bal['ratio'],balanced_se=bal['se'],
  z_balanced_vs_extrap=float((bal['ratio']-extrap)/np.hypot(bal['se'],ese)))
for r in rows: print('tau %.2f-%.2f  n=%9d  heart %8d  feather %10.1f  ratio %.4f +- %.4f'%(r['tau_from'],r['tau_to'],r['products'],r['heart'],r['feather'],r['ratio'],r['se']))
print({k:v for k,v in res.items() if k!='rows'})
json.dump(res,open('experiments/tilt.json','w'),indent=1)
