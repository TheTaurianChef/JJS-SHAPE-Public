import numpy as np, json
exec(open('experiments/lookalike.py').read().split("res={}")[0].replace("print('real twin pairs:',len(A))",""))
th=lambda x: x/2*np.log(x/(2*np.pi))-x/2-np.pi/8+1/(48*x)
mid=np.sort(A).astype(float); p=mid-1; q=mid+1; m=np.sqrt(p*q)
dth=np.append(th(m[1:])-th(m[:-1]),0.0); c=np.cos(dth)
def W(t,f):
    wm=np.log(p**3-1)*np.log(p)/np.pi/np.sqrt(m)*f; wp=np.log(p**3-1)*np.log(p)/np.pi/np.sqrt(p)*f; wq=np.log(q**3-1)*np.log(q)/np.pi/np.sqrt(q)*f
    out=np.empty(len(t))
    for i,tt in enumerate(t):
        on=m>tt
        out[i]=(wm[on]*np.cos(tt*np.log(m[on]))).sum()+(wp[~on]*np.cos(tt*np.log(p[~on]))+wq[~on]*np.cos(tt*np.log(q[~on]))).sum()
    return out
res={'(d) reference':auc(W(zz,1.0),W(TT,1.0)),'(d) x cos(delta theta)':auc(W(zz,c),W(TT,c))}
rng=np.random.default_rng(7); sh=[]
for k in range(5):
    cs=rng.permutation(c); sh.append(auc(W(zz,cs),W(TT,cs)))
res['shuffled control mean']=float(np.mean(sh)); res['shuffled control max']=float(np.max(sh))
res['mean cos']=float(c.mean()); res['frac negative']=float((c<0).mean())
for k,v in res.items(): print(f'{k:28s} {v:.4f}')
json.dump(res,open('experiments/dtheta.json','w'),indent=1)
