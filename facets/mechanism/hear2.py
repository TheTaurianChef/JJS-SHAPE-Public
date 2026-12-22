import numpy as np, mpmath as mp, json
from scipy.signal import find_peaks
P=np.load('P2e6.npy').astype(float); res=(P%30).astype(int)
cols=[1,7,11,13,17,19,23,29]
def k7(r):
    for l,lane in enumerate((1,29)):
        x=lane
        for k in range(4):
            if x==r: return k,l
            x=x*7%30
def tab(a,b):
    v=np.zeros(30,complex)
    for r in cols: k,l=k7(r); v[r]=(1j)**(a*k)*(-1)**(b*l)
    return v
T=np.arange(1.0,40.0,0.02); X=P[-1]
out={}
for a,b in [(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)]:
    v=tab(a,b); w=v[res]*np.log(P)*P**-0.5*(1-P/X)
    S=np.zeros(len(T))
    for i in range(0,len(T),100):
        tb=T[i:i+100]; z=np.exp(-1j*np.outer(tb,np.log(P)))@w
        if (a,b)==(0,0): z=z-X**(0.5-1j*tb)*(1/(0.5-1j*tb)-1/(1.5-1j*tb))
        S[i:i+100]=np.abs(z)   # |truncated -L'/L| on the line: each zero adds a bump
    if (a,b)==(0,0): S=S-np.abs(X**0.5*(1-0)/(0.5-1j*T))*0  # principal: leave as is
    pk,_=find_peaks(S,prominence=np.std(S)*1.0); peaks=T[pk]
    # true zeros: sign changes / minima of |L(1/2+it)|
    chi=[complex(x) for x in v]
    import os
    if os.path.exists('hear.json') and f'{a}{b}' in json.load(open('hear.json')): zs=json.load(open('hear.json'))[f'{a}{b}']['zeros']
    else: zs=None
    if zs is None:
     pass
    tt=np.arange(1.0,40.0,0.1)
    if zs is None:
     Lv=np.array([abs(mp.dirichlet(mp.mpc(0.5,t),chi)) for t in tt])
     mins=[i for i in range(1,len(tt)-1) if Lv[i]<Lv[i-1] and Lv[i]<Lv[i+1] and Lv[i]<0.3]
     zs=[]
     for i in mins:
      try:
            z=mp.findroot(lambda s: mp.dirichlet(s,chi), mp.mpc(0.5,tt[i]))
            if abs(z.real-0.5)<1e-6 and 1<z.imag<40: zs.append(float(z.imag))
      except Exception: pass
     zs=sorted(set(round(z,6) for z in zs))
    hit=sum(1 for z in zs if np.min(np.abs(peaks-z))<0.3) if len(peaks) else 0
    extra=sum(1 for p in peaks if np.min(np.abs(np.array(zs)-p))>0.3) if zs else len(peaks)
    out[f"{a}{b}"]=dict(zeros=zs,peaks=peaks.round(2).tolist(),hit=hit,extra=extra)
    print(f"chi(7)=i^{a} chi(29)={'+-'[b]}: {len(zs)} zeros on the line to height 40 (first {[round(z,2) for z in zs[:4]]}); heard {hit}/{len(zs)} within 0.3, {extra} false peaks",flush=True)
json.dump(out,open('hear.json','w'),indent=1)
