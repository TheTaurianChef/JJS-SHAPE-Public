# Short-range test: are mirror zeros less likely to sit right next to a pure zero? Against a slid ensemble, by height band.
import numpy as np
rng=np.random.default_rng(5)
za,zb=np.load('zeros_pm.npy',allow_pickle=True)
u=lambda z: z/(2*np.pi)*np.log(5*z/(2*np.pi*np.e))
def near(a,b,c):
    i=np.searchsorted(a,b).clip(1,len(a)-1); d=np.minimum(abs(b-a[i]),abs(b-a[i-1])); return np.mean(d<c)
for lo,hi in [(5,5000),(5000,10000),(10000,20000),(5,20000)]:
    a=u(za[(za>lo)&(za<hi)]); b=u(zb[(zb>lo)&(zb<hi)])
    for c in (0.05,0.1):
        r=near(a,b,c); s=np.array([near(a,b+rng.uniform(0,1),c) for _ in range(300)])
        print(f't {lo}-{hi} ({len(b)} zeros), within {c}: real {r:.4f}, slid {s.mean():.4f} +- {s.std():.4f}  ({(r-s.mean())/s.std():+.1f} sigma, ratio {r/s.mean():.3f})')
