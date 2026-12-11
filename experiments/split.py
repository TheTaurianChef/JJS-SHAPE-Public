import numpy as np, math
N=10**7
s=np.ones(N+1,dtype=bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.nonzero(s)[0]
lam=np.zeros(N+1)
for p in P:
    pk=p
    while pk<=N: lam[pk]=math.log(p); pk*=p
n=np.arange(N+1)
chi=np.where(n%4==1,1.0,np.where(n%4==3,-1.0,0.0))
race=np.cumsum(lam*chi)          # psi(x;4,1)-psi(x;4,3): split minus inert (with prime powers)
odd=P[P>2]
for X in [100,1000,10**4,10**5,10**6,10**7]:
    q=odd[odd<=X]; print(X,'split',int((q%4==1).sum()),'inert',int((q%4==3).sum()))
print('race sign changes up to 1e7:', int(np.sum(np.diff(np.sign(race[10:]))!=0)))
u=np.linspace(math.log(10),math.log(N),200000); x=np.exp(u)
r=race[np.floor(x).astype(int)]/np.sqrt(x)
w=np.hanning(len(u)); du=u[1]-u[0]
g=np.linspace(2,30,2801)
spec=np.abs(np.array([np.sum(r*w*np.exp(-1j*t*u))*du for t in g]))
pk=[round(g[i],2) for i in range(1,len(g)-1) if spec[i]>spec[i-1] and spec[i]>spec[i+1] and spec[i]>0.25*spec.max()]
print('peaks:',pk)
print('zeros of L(s,chi_4): 6.02 10.24 12.99 16.34 18.29 21.45 23.28 25.73 28.36')
print('mean of race/sqrt(x) (bias):', round(float(r.mean()),3))
