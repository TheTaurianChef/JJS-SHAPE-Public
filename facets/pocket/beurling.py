"""Fake primes that follow the rules (Beurling) vs the Weil-form knife-edge. Jason Viera Sr.'s push, 27 Dec."""
import numpy as np, math, json, sys
src=open('experiments/independence.py').read().split('EPS=')[0]; exec(src)
def system(qs,l2,rule=True,real_powers_from=None):
    """prime powers within the window; rule=True: q^m with weight log q/sqrt(q^m); else powers taken from real primes."""
    out=[]
    for i,q in enumerate(qs):
        if q>l2: continue
        out.append((q,math.log(q)*q**-0.5))
        if rule:
            m=2
            while q**m<=l2: out.append((q**m,math.log(q)*(q**m)**-0.5)); m+=1
        else:
            p=real_powers_from[i]; m=2
            while p**m<=l2: out.append((p**m,math.log(p)*(p**m)**-0.5)); m+=1
    return out
res={}
for l2 in (13,29,53):
    N=int(2*l2+40); (Ae,Ao),B,L=parts(l2,N)
    def form(ws):
        E,O=Ae.copy(),Ao.copy()
        for x,a in ws:
            be,bo=B(math.log(x)); E+=a*be; O+=a*bo
        return E,O
    P=primes(l2); row={'true':lowest(form(system(P,l2)))[0],'shift':{},'one7':{},'cramer':[]}
    print(l2,'true primes lowest %.2e'%row['true'],flush=True)
    for eps in (1e-6,-1e-6,1e-5,-1e-5,1e-4,-1e-4,1e-3,-1e-3,1e-2,-1e-2):
        qs=[p**(1+eps) for p in P]
        keep=lowest(form(system(qs,l2,True)))[0]; brk=lowest(form(system(qs,l2,False,P)))[0]
        row['shift'][eps]=(float(keep),float(brk)); print(f'  shift eps {eps:+g}: rule kept {keep:.2e} | rule broken {brk:.2e}',flush=True)
    if l2>=29:
        for d in (1e-4,-1e-4,1e-3,-1e-3,1e-2,-1e-2):
            qs=[p*(1+d) if p==7 else p for p in P]
            keep=lowest(form(system(qs,l2,True)))[0]; brk=lowest(form(system(qs,l2,False,P)))[0]
            row['one7'][d]=(float(keep),float(brk)); print(f'  7 moved {d:+g}: rule kept {keep:.2e} | powers left {brk:.2e}',flush=True)
    rng=np.random.default_rng(l2)
    for s in range(8):
        qs=[n for n in range(2,int(l2)+1) if rng.random()<1/max(math.log(n),1.0)]
        row['cramer'].append((qs,float(lowest(form(system(qs,l2,True)))[0])))
    print('  Cramer lowest:',[f'{c[1]:.1e}' for c in row['cramer']],flush=True)
    res[l2]=row
json.dump({str(k):v for k,v in res.items()},open('experiments/beurling.json','w'),indent=1,default=str)
