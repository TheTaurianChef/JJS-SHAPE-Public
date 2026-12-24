# Bagchi's strong recurrence: how often does zeta imitate itself? (Jason Viera Sr. & Claude, 24 Dec 2026)
import mpmath as mp, numpy as np, json, sys
mp.mp.dps=12
c=mp.mpc(0.75,100); r=0.05; K=[c+r*mp.exp(2j*mp.pi*k/8) for k in range(8)]
Z0=[mp.zeta(s) for s in K]
taus=np.arange(0.25,2000,0.25); taus=taus[np.abs(taus)>1]; D=np.empty(len(taus))
for i,t in enumerate(taus):
    D[i]=max(abs(mp.zeta(s+1j*t)-z) for s,z in zip(K,Z0))
np.save('facets/pocket/recurrence.npy',D)
out={}
for eps in (1.0,0.7,0.5,0.3,0.2,0.1):
    a=np.mean(D[taus<1000]<eps); b=np.mean(D[taus>=1000]<eps); out[eps]=(a,b)
    print(f'eps {eps:4}: share of shifts within eps  [0,1000): {a:.4f}   [1000,2000): {b:.4f}')
i=np.argmin(D); print(f'best imitation: tau = {taus[i]:.2f}, max error {D[i]:.4f}')
print('|zeta| on K ranges', min(abs(z) for z in Z0), max(abs(z) for z in Z0))
json.dump({str(k):v for k,v in out.items()},open('facets/pocket/recurrence.json','w'))
