# Zeta's landscape over the complex sheet (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, mpmath as mp, json
S=np.round(np.arange(-0.5,2.0001,0.05),3); T=np.round(np.arange(0.0,40.0001,0.1),2)
H=[];P=[]
for t in T:
    for s in S:
        try: z=complex(mp.fp.zeta(complex(s,t)))
        except Exception: z=complex(1e6,0)
        H.append(round(float(min(abs(z),50.0)),3)); P.append(round(float(np.angle(z)),2))
zs=[float(mp.zetazero(k).imag) for k in range(1,7)]
json.dump(dict(S=S.tolist(),T=T.tolist(),H=H,P=P,zeros=zs),open('land.json','w'))
print(len(H),zs)
