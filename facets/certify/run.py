import sys, json, time, math, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import certify as C, design as D
from flint import arb
w=1.0; out=[]; fn=sys.argv[3] if len(sys.argv)>3 else 'certs.json'
i0,i1=int(sys.argv[1]),int(sys.argv[2])
for i in range(i0,i1):
    T=20.0+2*math.pi*i; rng=np.random.default_rng(1000+i)
    n=int(round(D.count_in_window(T,w)))+1
    x=[float(v) for v in D.designed_positions(n,w,rng)] if n>1 else [0.0]
    t=time.time(); Q,G=C.build(x,arb(w),arb(T))
    r=C.float_room(Q,G); cert=None
    for f in (0.98,0.9,0.75,0.5):
        rr=float(f'{f*r:.3g}')
        if rr>0 and C.certify(Q,G,arb(rr)): cert=rr; break
    out.append(dict(i=i,T=T,window=[T-math.pi,T+math.pi],bumps=n,positions=x,room_float=r,certified=cert,seconds=time.time()-t))
    print(f"facet {i}: T={T:.2f} bumps {n} room {r:.4f} certified >= {cert} ({time.time()-t:.0f}s)",flush=True)
    json.dump(out,open(fn,'w'),indent=1)
