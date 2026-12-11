import numpy as np, math
# 1) Talbot vs zeta: a wave with energies n^2 revives exactly; with energies log n (zeta's arrows) it never does
M=60; n=np.arange(1,M+1); amp=n**-0.5
t=np.linspace(0.01,2*math.pi+0.01,200001)
tal=np.abs(np.exp(-1j*np.outer(t,n**2.0))@amp)/amp.sum()
print(f'Talbot-style energies n^2: best revival in (0, 2pi]: {tal.max():.4f} of full strength (at t = {t[tal.argmax()]:.4f}; exact revival at 2pi = {2*math.pi:.4f})')
for T in [1e3,1e4,1e5]:
    tt=np.linspace(1,T,int(T*40)); z=np.abs(np.exp(-1j*np.outer(tt,np.log(n)))@amp)/amp.sum() if T<=1e4 else None
    if z is None:
        best=0
        for a in np.arange(1,T,1e4):
            tt=np.linspace(a,a+1e4,400000); best=max(best,(np.abs(np.exp(-1j*np.outer(tt,np.log(n[:M])))@amp)/amp.sum()).max())
    else: best=z.max()
    print(f'zeta-style energies log n: best revival for t up to {T:g}: {best:.4f} of full strength')
# 2) Turan footprint: the prime count's wobble S(u) = (psi(e^u) - e^u)/e^(u/2), with and without a planted off-line zero
X=10**7
s=np.ones(X+1,bool); s[:2]=False
for i in range(2,int(X**.5)+1):
    if s[i]: s[i*i::i]=False
lam=np.where(s,np.log(np.arange(X+1,dtype=float).clip(1)),0.0)
for p in np.nonzero(s[:int(X**.5)+1])[0]:
    q=int(p)*int(p)
    while q<=X: lam[q]=math.log(p); q*=int(p)
psi=np.cumsum(lam)
g=14.134725
def term(x,rho): return -2*np.real(x**rho/rho)
print('\nlargest |wobble| in each window of log x (true primes, then with zero #1 moved off the line):')
for lo in range(6,16,2):
    u=np.linspace(lo,lo+2,4000); x=np.exp(u); xi=np.minimum(x.astype(np.int64),X)
    S=(psi[xi]-x)/np.sqrt(x)
    row=[f'true {np.abs(S).max():.2f}']
    for b in [0.6,0.75]:
        fake=S+(term(x,complex(b,g))/2+term(x,complex(1-b,g))/2-term(x,complex(0.5,g)))/np.sqrt(x)
        row.append(f'zero at {b}: {np.abs(fake).max():.2f}')
    print(f'  log x in [{lo},{lo+2}] (x up to {math.exp(lo+2):,.0f}): '+' | '.join(row))
