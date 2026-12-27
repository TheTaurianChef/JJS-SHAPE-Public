import numpy as np, json
from math import pi
z=np.load('data/zeros1500.npy'); z=z[z>20]; rng=np.random.default_rng(21); T=rng.uniform(z.min(),z.max(),20000)
phi=(1+5**.5)/2; th=lambda t: t/2*np.log(t/(2*pi))-t/2-pi/8+1/(48*t)
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return s
S=primes(30002); P=np.nonzero(S)[0]; P=P[(P>=200)&(P<=30000)].astype(float)
istw=np.array([S[int(p)-2] or S[int(p)+2] for p in P])
w0=np.log(P)*P**-.5
tb=np.where(istw, 12*(P*(P+2)+1)/P**2, 1.0)            # twin weight boost from 12(pq+1), scaled by p^2 so it stays O(12)
w1=w0*tb; w1*=w0.sum()/w1.sum()
def W(t,w):
    out=np.zeros(len(t))
    for k in range(0,len(P),500): out+=(w[k:k+500]*np.cos(np.outer(t,np.log(P[k:k+500])))).sum(1)
    return out
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
gold=lambda t: np.sin(phi*th(t))/np.sqrt(np.log(t)/t)
res={}
for name,w,g in (('baseline',w0,False),('twin boost 12(pq+1)',w1,False),('golden phase',w0,True),('both',w1,True)):
    a,b=W(z,w),W(T,w)
    if g: a,b=a*gold(z),b*gold(T)
    res[name]=auc(a,b); print(f'{name:22s} AUC {res[name]:.4f}')
json.dump(res,open('experiments/eqwheels.json','w'),indent=1)
