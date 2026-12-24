# Decay RH: keep the mirror, drop the Euler product (Jason Viera Sr. & Claude, 24 Dec 2026)
import mpmath as mp, numpy as np, sys
mp.mp.dps=15
c4=[0,1,0,-1]; c5=[0,1,-1,-1,1]; c20=[c4[n%4]*c5[n%5] for n in range(20)]
L=lambda s,c: mp.dirichlet(s,c)
F0={'Euler product (zeta x L_-20)':lambda s: mp.zeta(s)*L(s,c20),
   'mirror only (Epstein x^2+5y^2)':lambda s: (mp.zeta(s)*L(s,c20)+L(s,c4)*L(s,c5))/2}
F={k:v for k,v in F0.items() if (len(sys.argv)<3 or sys.argv[2] in k)}
T=float(sys.argv[1]) if len(sys.argv)>1 else 60
for name,f in F.items():
    R=set()
    for re in (0.2,0.5,0.8):
        for im in np.arange(1,T,0.6):
            try:
                r=mp.findroot(f,mp.mpc(re,im))
                if 0<r.real<1 and 0.5<r.imag<T and abs(f(r))<1e-9: R.add((round(float(r.real),5),round(float(r.imag),4)))
            except Exception: pass
    R=sorted(R,key=lambda z:z[1]); off=[z for z in R if abs(z[0]-0.5)>1e-4]
    print(f'{name}: {len(R)} zeros with 0<t<{T:g}; ON the line {len(R)-len(off)}, OFF {len(off)}', off[:6],flush=True)
