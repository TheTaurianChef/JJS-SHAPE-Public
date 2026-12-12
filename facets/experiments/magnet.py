import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import sys, json, math, numpy as np
sys.path.insert(0,_os.path.join(_HERE,'..')); import zside as Zs, pside as P
F=json.load(open(_os.path.join(_HERE,'..','certify','certificates_17_1902.json')))
LN,WT=P.primepowers(2.0e6)            # log n, Lambda(n)/sqrt(n), n <= 2e6 (= T^2 at T ~ 1400)
out=[]
for f in F:
    T=f['T']; row=dict(i=f['i'],T=T,room=f['certified'],bumps=f['bumps'])
    t=np.linspace(T-math.pi,T+math.pi,241)
    for a in (0.5,1.0,1.5,2.0):
        X=min(T**a,2.0e6); k=np.searchsorted(LN,math.log(X),'right'); ln=LN[:k]; wt=WT[:k]*(1-ln/math.log(X))
        S=np.zeros(len(t),complex)
        for c0 in range(0,k,200000):
            S+=np.exp(-1j*np.outer(t,ln[c0:c0+200000]))@wt[c0:c0+200000]
        row[f'm{a}']=float(np.mean(np.abs(S)**2)/max(1e-12,np.sum(wt**2)))   # normalised local fluctuation
    if T<1900:
        x=np.array(f['positions']); j=int(np.argmin(np.abs(Zs.Z-T)))
        row['dcrit']=Zs.delta_crit([(x,T)],1.0,j,hi=0.4) if len(x)>1 else None
    out.append(row)
json.dump(out,open(_os.path.join(_HERE,'magnet.json'),'w'))
y=np.log([r['room'] for r in out])
for a in (0.5,1.0,1.5,2.0):
    m=np.log([r[f'm{a}'] for r in out]); print(f"prime range X = T^{a}: corr(log room, log local fluctuation) = {np.corrcoef(y,m)[0,1]:+.2f}")
o=np.argsort(y)[:8]; print("weakest certified facets:",[(round(out[k]['T']),round(out[k]['room'],3),round(out[k]['m1.0'],2)) for k in o])
print("median fluctuation (X=T):",round(np.median([r['m1.0'] for r in out]),2))
