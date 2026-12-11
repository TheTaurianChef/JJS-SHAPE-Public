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
psi=np.cumsum(lam)
# signal in u=log x
u=np.linspace(math.log(10),math.log(N),200000)
x=np.exp(u); r=(psi[np.floor(x).astype(int)]-x)/np.sqrt(x)
flips=np.sum(np.diff(np.sign(psi[10:N+1]-np.arange(10,N+1)))!=0)
print('sign flips of psi(x)-x for 10<=x<=1e7:',flips)
w=np.hanning(len(u)); du=u[1]-u[0]
g=np.linspace(5,60,5501)
spec=np.abs(np.array([np.sum(r*w*np.exp(-1j*t*u))*du for t in g]))
pk=[i for i in range(1,len(g)-1) if spec[i]>spec[i-1] and spec[i]>spec[i+1] and spec[i]>0.25*spec.max()]
print('peaks at:',[round(g[i],2) for i in pk])
print('zeta zeros: 14.13 21.02 25.01 30.42 32.94 37.59 40.92 43.33 48.01 49.77 52.97 56.45 59.35')
np.save('spec.npy',np.vstack([g,spec]))
