import numpy as np, json, math
X=10**8
s=np.ones(X+1,bool);s[:2]=False
for i in range(2,int(X**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.nonzero(s)[0]; del s
cols=[1,7,11,13,17,19,23,29]
# clock position k (7^k mod 30 lands on the column, k=0..3) and lane (mirror) sign
def k7(r):
    for lane in (1,29):
        x=lane
        for k in range(4):
            if x==r: return k,(0 if lane==1 else 1)
            x=x*7%30
chars=[(a,b) for a in range(4) for b in range(2)]   # chi(7)=i^a, chi(29)=(-1)^b
def chi(a,b,r):
    k,l=k7(r); return (1j)**(a*k)*(-1)**(b*l)
tab={(a,b):np.array([chi(a,b,r) for r in range(30)]) if False else None for a,b in chars}
for a,b in chars:
    v=np.zeros(30,complex)
    for r in cols: v[r]=chi(a,b,r)
    tab[(a,b)]=v
# sanity: multiplicative
for a,b in chars:
    v=tab[(a,b)]
    assert all(abs(v[r*q%30]-v[r]*v[q])<1e-12 for r in cols for q in cols)
P=P[P>5]; lp=np.log(P.astype(float)); res=P%30
xs=np.unique(np.logspace(3,8,400).astype(np.int64))
idx=np.searchsorted(P,xs,side='right')
out={}
for a,b in chars:
    w=tab[(a,b)][res]*lp; cum=np.concatenate([[0],np.cumsum(w)])[idx]
    main=(xs-0.0) if (a,b)==(0,0) else 0
    E=(cum-main)/np.sqrt(xs)
    out[f"{a}{b}"]=dict(max_abs=float(np.max(np.abs(E[xs>1e4]))),end=complex(E[-1]).__repr__())
    print(f"chi(7)=i^{a} chi(29)={'+' if b==0 else '-'}: |theta(x,chi) - main|/sqrt(x) max over 1e4..1e8 = {np.max(np.abs(E[xs>1e4])):.3f}, at 1e8: {E[-1]:.3f}")
# column counts from the notes
cnt={r:int(np.sum(res==r)) for r in cols}; print('primes per column to 1e8:',cnt, 'spread', max(cnt.values())-min(cnt.values()))
json.dump(dict(per_char=out,cols=cnt),open('mech.json','w'),indent=1)
np.save('P2e6.npy',P[P<2_000_000])
