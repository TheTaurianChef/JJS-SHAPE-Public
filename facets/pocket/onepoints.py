import mpmath as mp, numpy as np, json
mp.mp.dps=15
f=lambda s: mp.zeta(s)-1
pts=[]
for t0 in np.arange(10,500.01,0.2):
    for s0 in (0.3,0.6,0.9):
        try: r=mp.findroot(f,mp.mpc(s0,t0))
        except Exception: continue
        if 9.5<r.imag<500.5 and -2<r.real<4 and abs(f(r))<1e-10: pts.append((float(r.real),float(r.imag)))
pts=sorted(pts,key=lambda x:x[1]); U=[]
for p in pts:
    if not U or abs(p[1]-U[-1][1])>1e-6 or abs(p[0]-U[-1][0])>1e-6:
        if all(abs(p[1]-u[1])>1e-6 or abs(p[0]-u[0])>1e-6 for u in U[-5:]): U.append(p)
U=[u for u in U if 10<=u[1]<=500]
json.dump(U,open('facets/pocket/onepoints.json','w'))
print(len(U))
