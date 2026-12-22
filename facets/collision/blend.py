import numpy as np, mpmath as mp, json, time
mp.mp.dps=15
chi=[0,1,1j,-1j,-1]; chib=[0,1,-1j,1j,-1]
def Lam(s,c): return (5/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2)*mp.dirichlet(s,c)
s0=mp.mpc(0.3,2.1); W=Lam(s0,chi)/Lam(1-s0,chib); phi=mp.arg(W)/2
# on the line, scale out the Gamma decay so values stay O(1): use e^{-i phi} * (Lam / |gamma part|)
T=np.arange(1.0,300.0,0.01); t0=time.time()
def row(t):
    s=mp.mpc(0.5,t); G=abs((5/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2))
    a=mp.e**(-1j*phi)*Lam(s,chi)/G; b=mp.e**(1j*phi)*Lam(s,chib)/G
    return float(mp.re(a)),float(mp.re(b))
A=np.array([row(t) for t in T]); print(f'{len(T)} points in {time.time()-t0:.0f}s',flush=True)
np.save('blend_line.npy',np.c_[T,A])
def Ntot(t): return t/(2*np.pi)*np.log(5*t/(2*np.pi*np.e))+0.0
out={}
for a in (1.0,0.9,0.8,0.75,0.72,0.70,0.65,0.6,0.5):
    f=a*A[:,0]+(1-a)*A[:,1]; i=np.nonzero(np.sign(f[:-1])*np.sign(f[1:])<0)[0]
    z=T[i]-f[i]*(T[i+1]-T[i])/(f[i+1]-f[i])
    d=np.diff(z); mid=(z[1:]+z[:-1])/2; s=d*np.log(5*mid/(2*np.pi))/(2*np.pi)
    k=np.argmin(s); tc=(2*d[k])**2/8
    out[a]=dict(on_line=int(len(z)),expected=float(Ntot(299.99)),min_gap=float(s[k]),at=float(mid[k]),share_lt_02=float(np.mean(s<0.2)),share_lt_03=float(np.mean(s<0.3)),t_collide=float(tc))
    print(f"a={a:.2f}: on line {len(z)} (all zeros ~{Ntot(299.99):.0f}); closest normalized gap {s[k]:.4f} at t={mid[k]:.2f}; collision time {tc:.2e}; gaps<0.2: {np.mean(s<0.2):.4f}, <0.3: {np.mean(s<0.3):.4f}",flush=True)
json.dump({str(k):v for k,v in out.items()},open('blend.json','w'),indent=1)
