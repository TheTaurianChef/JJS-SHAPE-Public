# North Stars: zeros of zeta' and the near-collisions (Jason Viera Sr. & Claude, 24 Dec 2026)
import mpmath as mp, numpy as np, json
mp.mp.dps=15
Z=np.load('facets/halo/zeta_zeros_20000.npy'); Z=Z[(Z>20)&(Z<1000)]
d=lambda s: mp.zeta(s,1,1)
rows=[]
for a,b in zip(Z[:-1],Z[1:]):
    try: r=mp.findroot(d,mp.mpc(0.75,(a+b)/2))
    except Exception: continue
    if not (a-1<r.imag<b+1 and 0.4<r.real<2): continue
    m=(a+b)/2; bump=abs(float(mp.siegelz(m)))
    mg=2*np.pi/np.log(m/(2*np.pi))
    rows.append((float(r.imag),float(r.real)-0.5,(b-a)/mg,bump))
R=np.array(rows); beta=R[:,1]; g=R[:,2]; bump=R[:,3]
print(len(R),'North Stars found between heights 20 and 1000; all to the RIGHT of the line:',bool((beta>0).all()),'; closest',beta.min().round(4))
c=np.corrcoef(np.log(beta),np.log(g))[0,1]; c2=np.corrcoef(np.log(beta),np.log(bump))[0,1]
print(f'correlation of log(distance to line) with log(gap): {c:.2f}; with log(bump): {c2:.2f}')
k=max(1,len(R)//20); i=np.argsort(beta)[:k]; j=np.argsort(g)[:k]
print(f'of the {k} North Stars closest to the line, {len(set(i)&set(j))} sit at one of the {k} closest zero pairs')
print('5 closest:',[(round(R[x,0],2),round(beta[x],4),round(g[x],3)) for x in i[:5]])
r=mp.findroot(d,mp.mpc(0.6,7005.08)); print('Lehmer pair 7005: North Star at',r,' distance',float(r.real)-0.5)
json.dump({'n':len(R),'corr_gap':c,'corr_bump':c2},open('facets/pocket/northstar.json','w'))
