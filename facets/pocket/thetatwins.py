import numpy as np, math, json, time
from sympy import isprime
def theta(t): return t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)+7/(5760*t**3)
def Z(t):
    t=np.atleast_1d(np.asarray(t,float)); a=np.sqrt(t/(2*np.pi)); N=int(a.max()); th=theta(t); s=np.zeros_like(t)
    for lo in range(1,N+1,4000):
        n=np.arange(lo,min(lo+4000,N+1)); ok=n[None,:]<=np.floor(a)[:,None]
        s+=np.sum(ok*np.cos(th[:,None]-np.outer(t,np.log(n)))/np.sqrt(n),axis=1)
    p=a-np.floor(a); C0=np.cos(2*np.pi*(p*p-p-1/16))/np.cos(2*np.pi*p)
    return 2*s+(-1.0)**(np.floor(a)-1)*a**-0.5*C0
def inv_theta(V):
    t=max(20.0,2*V/math.log(max(V,10)))
    for _ in range(60): t-= (theta(t)-V)/(0.5*math.log(t/(2*math.pi)))
    return t
def nearest_zero_dist(t):
    sp=2*math.pi/math.log(t/(2*math.pi)); w=np.linspace(t-2*sp,t+2*sp,161); z=Z(w)
    i=np.where(np.sign(z[:-1])!=np.sign(z[1:]))[0]
    if len(i)==0: return None
    roots=[]
    for k in i:
        a,b,fa=w[k],w[k+1],z[k]
        for _ in range(25):
            m=(a+b)/2; fm=Z(m)[0]
            if np.sign(fm)==np.sign(fa): a,fa=m,fm
            else: b=m
        roots.append((a+b)/2)
    return min(abs(r-t) for r in roots)/sp
t0=time.time(); rng=np.random.default_rng(3)
mids=[m for m in range(6,6001,6) if isprime(m-1) and isprime(m+1)]
non=[m for m in range(6,6001,6) if not(isprime(m-1) and isprime(m+1))]
V=lambda m: m*(m*m-2)/2
tw=[];ct=[]
for m in mids:
    tw.append(nearest_zero_dist(inv_theta(V(m))))
    near=[c for c in non if abs(c-m)<=120]; 
    for c in rng.choice(near,size=min(3,len(near)),replace=False): ct.append(nearest_zero_dist(inv_theta(V(c))))
tw=np.array([x for x in tw if x is not None]); ct=np.array([x for x in ct if x is not None])
from scipy.stats import mannwhitneyu
u=mannwhitneyu(tw,ct)
print("twin pairs:",len(tw),"controls:",len(ct),"time",round(time.time()-t0),"s")
print("11,13 check: V=%.0f, t=%.2f"%(V(12),inv_theta(V(12))))
print("mean distance to nearest zero (in mean spacings): twins %.3f, controls %.3f, p = %.3f"%(tw.mean(),ct.mean(),u.pvalue))
print("share within 0.1 spacing: twins %.3f, controls %.3f"%((tw<0.1).mean(),(ct<0.1).mean()))
json.dump(dict(twins=tw.tolist(),controls=ct.tolist(),p=u.pvalue,mean_tw=tw.mean(),mean_ct=ct.mean()),open("experiments/thetatwins.json","w"),indent=1)
