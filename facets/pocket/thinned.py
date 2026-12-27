import numpy as np, json
exec(open('experiments/lookalike.py').read().split("res={}")[0].replace("print('real twin pairs:',len(A))",""))
def Wf(t,mid,wfun,trig):
    mid=mid.astype(float); p=mid-1; q=mid+1; m=np.sqrt(p*q)
    wm=wfun(p,m); wp=wfun(p,p); wq=wfun(q,q); out=np.empty(len(t))
    for i,tt in enumerate(t):
        on=m>tt
        out[i]=(wm[on]*trig(tt*np.log(m[on]))).sum()+(wp[~on]*trig(tt*np.log(p[~on]))+wq[~on]*trig(tt*np.log(q[~on]))).sum()
    return out
cases={'step-3 reference (zeta weight, cosine)':(lambda p,x: np.log(p*(p+2)+1)/np.sqrt(np.sqrt(p*(p+2)+1)) if x is not p else np.log(x)/np.sqrt(x),np.cos),
       '(a) log p log(p^3-1)/pi, sine':(lambda p,x: np.log(p)*np.log(p**3-1)/np.pi,np.sin),
       '(b) same with 1/sqrt(m), sine':(lambda p,x: np.log(p)*np.log(p**3-1)/np.pi/np.sqrt(x),np.sin),
       '(c) as stated but cosine':(lambda p,x: np.log(p)*np.log(p**3-1)/np.pi,np.cos),
       '(d) with 1/sqrt(m), cosine':(lambda p,x: np.log(p)*np.log(p**3-1)/np.pi/np.sqrt(x),np.cos)}
res={}
for k,(wf,tr) in cases.items():
    res[k]=auc(Wf(zz,A,wf,tr),Wf(TT,A,wf,tr)); print(f'{k:42s} {res[k]:.4f}',flush=True)
json.dump(res,open('experiments/thinned.json','w'),indent=1)
