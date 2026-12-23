# Is there a floor under how completely the ripples cancel? (Jason Viera Sr. & Claude, 23 Dec 2026)
# Z(t) by Riemann-Siegel with its first correction term (error ~ t^(-3/4)), vectorized.
import numpy as np, json, time
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[Z>100]
def theta(t): return t/2*np.log(t/(2*np.pi))-t/2-np.pi/8+1/(48*t)+7/(5760*t**3)
def Zf(t):
    t=np.asarray(t,float); a=np.sqrt(t/(2*np.pi)); N=np.floor(a).astype(int); p=a-N; th=theta(t)
    out=np.zeros_like(t)
    for n in range(1,N.max()+1):
        m=n<=N; out[m]+=2/np.sqrt(n)*np.cos(th[m]-t[m]*np.log(n))
    C0=np.cos(2*np.pi*(p*p-p-1/16))/np.cos(2*np.pi*p)
    return out+(-1.0)**(N-1)*a**-0.5*C0
t0=time.time()
fr=np.linspace(0,1,13)[1:-1]
T=Z[:-1,None]+(Z[1:]-Z[:-1])[:,None]*fr[None,:]
B=np.abs(Zf(T.ravel())).reshape(T.shape).max(1); G=np.diff(Z)
w=100
med=np.array([np.median(B[max(0,i-w):i+w]) for i in range(len(B))]); mg=np.array([np.median(G[max(0,i-w):i+w]) for i in range(len(G))])
S=B/med; g=G/mg
print(f'{len(B)} bumps, heights {Z[0]:.0f}-{Z[-1]:.0f}, {time.time()-t0:.0f}s; check: Z at the zeros max {np.abs(Zf(Z[::500])).max():.1e}')
for n in (100,300,1000,3000,10000,len(S)):
    i=np.argmin(S[:n]); print(f'first {n:6d} pairs: smallest scaled bump {S[i]:.5f} at t = {Z[i]:.3f} (gap {g[i]:.3f} of typical)')
m=g<0.4; k=np.polyfit(np.log(g[m]),np.log(S[m]),1)[0]; print(f'small gaps: scaled bump ~ (scaled gap)^{k:.2f}')
print('5 smallest:',[f'{x:.5f}' for x in np.sort(S)[:5]],' share below 0.01:',f'{np.mean(S<0.01):.5f}')
json.dump({'n':int(len(S)),'running_min':{str(n):float(S[:n].min()) for n in (100,300,1000,3000,10000,len(S))},'exponent':float(k)},open('facets/pocket/floor.json','w'))
