import numpy as np, json
from scipy.integrate import quad
C2=0.6601618
sp=np.ones(200001,bool); sp[:2]=False
for i in range(2,448):
    if sp[i]: sp[i*i::i]=False
odd=np.flatnonzero(sp)[1:]
def S(h):
    v=2*C2
    for p in odd:
        if p>h: break
        if h%p==0: v*=(p-1)/(p-2)
    return v
H=np.arange(2,20001,2); c=float(sum(S(h)/h**2 for h in H))
N=10**9; seg=10**7; bp=np.flatnonzero(sp[:31700])
G=0.0; T=0.0; last=None; out={}; nextcut=10**3
for lo in range(0,N,seg):
    hi=lo+seg; s=np.ones(hi-lo,bool)
    if lo==0: s[:2]=False
    for p in bp:
        st=max(p*p,((lo+p-1)//p)*p)
        if st<hi: s[st-lo::p]=False
    if lo==0: s[bp[bp<hi]]=True
    P=np.flatnonzero(s)+lo
    if last is not None: P=np.r_[last,P]
    g=np.diff(P).astype(float); ends=P[1:]
    for cut in [10**k for k in range(3,10)]:
        if lo<cut<=hi:
            sel=ends<=cut; Gc=G+(1/g[sel]**2).sum(); Tc=T+(g[sel]==2).sum()*0.25
            I=quad(lambda t:1/np.log(t)**2,2,cut,limit=200)[0]
            out[cut]=dict(G=float(Gc),twins_part=float(Tc),twin_share=float(Tc/Gc),ratio=float(Gc/I),c=c)
            print(f'{cut:>13,}',{a:round(b,5) for a,b in out[cut].items()},flush=True)
    G+=(1/g**2).sum(); T+=(g==2).sum()*0.25; last=P[-1]
json.dump({str(k):v for k,v in out.items()},open('experiments/gapengine.json','w'),indent=1)
