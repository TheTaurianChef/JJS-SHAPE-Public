import numpy as np, json
N=10**7+200
s=np.ones(N+1,bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.flatnonzero(s); M=np.flatnonzero(s[:-2]&s[2:])+1   # twin middles
P=P[(P>=5)&(P<10**7)]; m=M[np.searchsorted(M,P+2)].astype(float); p=P.astype(float)
logk=np.log(p*p-4)+np.log(m*m-1)
res={}
# (1) real axis
sig=np.array([0.26,0.27,0.28,0.30,0.33,0.36,0.4,0.5,0.6]); real=[];fake=[]
cut=P<10**5
for sg in sig:
    t=np.exp(-sg*logk); real.append(float(t.sum())); fake.append(float(t[cut].sum()))
res['real_axis']=dict(sigma=sig.tolist(),twins_forever=real,twins_stop_1e5=fake)
print('real axis'); [print('  s=%.2f  forever %.6f   stop@1e5 %.6f'%(a,b,c)) for a,b,c in zip(sig,real,fake)]
# (2) zeros
def Z(sv,tv,L):
    S=sv[:,None]+1j*tv[None,:] if np.ndim(sv) else None
lk2=logk[P<2000]; lk5=logk[P<10**5]
ss=np.linspace(0.26,1.5,125); tt=np.linspace(0.05,60,1200)
grid=np.zeros((len(ss),len(tt)))
for i,sg in enumerate(ss):
    z=np.exp(-np.outer(sg+1j*tt,lk2)).sum(1); grid[i]=np.abs(z)
cand=[]
for i in range(1,len(ss)-1):
    for j in range(1,len(tt)-1):
        w=grid[i-1:i+2,j-1:j+2]
        if grid[i,j]==w.min() and grid[i,j]<0.05*np.median(np.abs(grid[i])+1e-30): cand.append(ss[i]+1j*tt[j])
def newton(s0,lk,it=60):
    sv=s0
    for _ in range(it):
        e=np.exp(-sv*lk); f=e.sum(); d=(-lk*e).sum()
        step=f/d; sv=sv-step
        if abs(step)<1e-12: break
    return sv,abs(np.exp(-sv*lk).sum())
zeros=[]
for c in cand:
    a,ra=newton(c,lk2); b,rb=newton(a,lk5)
    if rb<1e-9 and abs(a-b)<0.01 and 0.25<b.real<2 and 0<b.imag<60: zeros.append(b)
zs=[]
for z in sorted(zeros,key=lambda z:z.imag):
    if all(abs(z-w)>1e-6 for w in zs): zs.append(z)
res['zeros']=[[float(z.real),float(z.imag)] for z in zs]
res['max_real_part']=max(z.real for z in zs) if zs else None
res['real_part_spread']=float(np.std([z.real for z in zs])) if zs else None
print('stable zeros found:',len(zs)); [print('  %.4f + %.4f i'%(z.real,z.imag)) for z in zs[:25]]
json.dump(res,open('experiments/kzeta.json','w'),indent=1); np.save('experiments/kzeta_grid.npy',grid)
