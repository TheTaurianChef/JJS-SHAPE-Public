# Jason: "Symmetry forces the zeros on the line ... (p^3+1)(p^3-1)^(1-s)" (Jason Viera Sr. & Claude, 23 Dec 2026)
# Build his term with the s <-> 1-s mirror built in, and see where the zeros go.
import mpmath as mp, numpy as np
mp.mp.dps=30
def G(s,P):  # sum over P of (p^3+1)[(p^3-1)^(s-1/2) + (p^3-1)^(1/2-s)]
    return sum((p**3+1)*(mp.power(p**3-1,s-0.5)+mp.power(p**3-1,0.5-s)) for p in P)
def zeros(P,T=60):
    R=set()
    for re in np.linspace(-1.5,2.5,17):
        for im in np.linspace(0.1,T,500):
            try:
                r=mp.findroot(lambda s:G(s,P),mp.mpc(re,im))
                if 0<r.imag<T and abs(G(r,P))<1e-15*abs(G(mp.mpc(r.real,0),P)): R.add((round(float(r.real),7),round(float(r.imag),7)))
            except Exception: pass
    return sorted(R,key=lambda z:z[1])
for P in ([2],[2,3],[2,3,5,7],[2,3,5,7,11,13]):
    R=zeros(P); on=sum(abs(x-0.5)<1e-6 for x,_ in R)
    off=[z for z in R if abs(z[0]-0.5)>=1e-6]
    print(f'P={P}: {len(R)} zeros with 0<Im s<60, ON the line: {on}, off: {len(off)}', ('e.g. '+str(off[:3])) if off else '')
print('(p^3+1)(p^3-1) = p^6 - 1:', [(p,p**6-1,(p**6-1)%504) for p in (11,13,17)])
