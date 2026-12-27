import numpy as np, json, time
t0=time.time(); N=10**9; seg=10**7
base=np.ones(31700,bool); base[:2]=False
for i in range(2,180):
    if base[i]: base[i*i::i]=False
bp=np.flatnonzero(base)
edges=np.logspace(4,9,4001); cp=np.zeros(4000); ct=np.zeros(4000); prev_last=None
for lo in range(0,N,seg):
    hi=lo+seg+2; s=np.ones(hi-lo,bool)
    if lo==0: s[:2]=False
    for p in bp:
        st=max(p*p,((lo+p-1)//p)*p)
        if st>=hi: continue
        s[st-lo::p]=False
    if lo==0: s[bp[bp<hi]]=True
    P=np.flatnonzero(s[:seg])+lo; cp+=np.histogram(P,edges)[0]
    T=np.flatnonzero(s[:seg]&s[2:seg+2])+lo+1; ct+=np.histogram(T,edges)[0]
print('sieved',time.time()-t0,'s; primes',cp.sum(),'twins',ct.sum(),flush=True)
np.savez('experiments/boost_counts.npz',cp=cp,ct=ct,edges=edges)
