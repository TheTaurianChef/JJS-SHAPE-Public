import numpy as np, math
N=10**8
s=np.ones(N+1,dtype=bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.nonzero(s)[0]
lam=np.zeros(N+1)
lam[P]=np.log(P)
for p in P[P<=int(N**.5)]:
    pk=p*p
    while pk<=N: lam[pk]=math.log(p); pk*=p
psi=np.cumsum(lam)
x=np.arange(N+1,dtype=float)
# energy E(X) = int_2^X (psi(x)-x)^2 / x^2 dx, psi is a step function; integrate exactly per unit interval approx by midpoint
f=((psi[2:N]-x[2:N]-0.5)**2)/(x[2:N]+0.5)**2
E=np.cumsum(f)
for X in [10**3,10**4,10**5,10**6,10**7,10**8-1]:
    e=E[X-3]; print(X, round(e,3), round(e/math.log(X),4))
c=2+0.5772156649015329-math.log(4*math.pi)
print('sum 1/|rho|^2 =',c)
# slope over log X between 1e5 and 1e8
print('slope 1e5..1e8:', (E[10**8-4]-E[10**5-3])/(math.log(10**8)-math.log(10**5)))
print('slope 1e6..1e8:', (E[10**8-4]-E[10**6-3])/(math.log(10**8)-math.log(10**6)))
