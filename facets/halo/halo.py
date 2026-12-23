# The halo: zeros wrapped round a circle by log n; Landau's lean toward angle pi (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json
g=np.load('zeta_zeros_20000.npy'); T=g[-1]; N=len(g)
def Lam(n):
    for p in range(2,n+1):
        if n%p==0:
            m=n
            while m%p==0: m//=p
            return math.log(p) if m==1 else 0.0
rows=[]
print(f'{N} zeros up to T = {T:.0f}')
print('  n  Lambda(n)   measured mean cos(gamma log n)   Landau prediction   sigma(noise)   lean toward pi?')
for n in range(2,13):
    c=np.cos(g*math.log(n)); m=c.mean()
    pred=-(T/(2*math.pi))*Lam(n)/math.sqrt(n)/N
    noise=1/math.sqrt(2*N)
    rows.append(dict(n=n,Lam=Lam(n),mean=float(m),pred=pred,z=float(m/noise)))
    print(f' {n:2d}  {Lam(n):8.4f}   {m:+.5f}                         {pred:+.5f}          {m/noise:+6.1f}        {"yes" if m<-3*noise else ("no lean" if abs(m)<3*noise else "toward 0")}')
# angle histograms for the picture
H={n:np.histogram(np.mod(g*math.log(n),2*math.pi),bins=72,range=(0,2*math.pi))[0].tolist() for n in (2,3,5,6,7)}
json.dump(dict(N=N,T=float(T),rows=rows,hist=H),open('halo.json','w'))
