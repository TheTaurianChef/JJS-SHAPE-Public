import numpy as np, json, time
N=10**9; seg=10**7; base=np.ones(31700,bool); base[:2]=False
for i in range(2,180):
    if base[i]: base[i*i::i]=False
bp=np.flatnonzero(base); mids=[]; prs=[]
def segment(lo):
    hi=lo+seg+2; s=np.ones(hi-lo,bool)
    if lo==0: s[:2]=False
    for p in bp:
        st=max(p*p,((lo+p-1)//p)*p)
        if st<hi: s[st-lo::p]=False
    if lo==0: s[bp[bp<hi]]=True
    return s
for lo in range(0,N+seg,seg):
    s=segment(lo); mids.append(np.flatnonzero(s[:seg]&s[2:seg+2])+lo+1)
M=np.concatenate(mids)
Z=0.0; R=0.0; Z26=0.0; out={}; dec=10**3
for lo in range(0,N,seg):
    s=segment(lo); P=np.flatnonzero(s[:seg]).astype(np.int64)+lo; P=P[(P>=5)&(P<N)]
    m=M[np.searchsorted(M,P+2)].astype(float); p=P.astype(float)
    lk=np.log(p*p-4)+np.log(m*m-1)
    # accumulate in decade order
    for cut in [10**k for k in range(3,10)]:
        if lo<cut<=lo+seg or (lo==0 and cut<=seg):
            sel=P<cut; Zc=Z+np.exp(-0.25*lk[sel]).sum(); Rc=R+(1/p[sel]).sum()+(0.5+1/3.0 if True else 0); Z26c=Z26+np.exp(-0.26*lk[sel]).sum()
            out[cut]=dict(Z_quarter=float(Zc),sum_1_over_p=float(Rc),D=float(Zc-Rc),Z_026=float(Z26c))
    Z+=np.exp(-0.25*lk).sum(); R+=(1/p).sum(); Z26+=np.exp(-0.26*lk).sum()
for k,v in sorted(out.items()): print(f'{k:>11,}',{a:round(b,6) for a,b in v.items()},flush=True)
json.dump({str(k):v for k,v in out.items()},open('experiments/kzeta_quarter.json','w'),indent=1)
