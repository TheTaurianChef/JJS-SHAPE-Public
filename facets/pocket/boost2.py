import numpy as np, json
from scipy.special import expi
d=np.load('experiments/boost_counts.npz'); cp,ct,ed=d['cp'],d['ct'],d['edges']
li=lambda x: expi(np.log(x)); C2=0.6601618
Z=np.sort(np.load('facets/halo/zeta_zeros_20000.npy')); Z=Z[Z<550]
le=np.log(ed); zt=np.zeros(len(ed))
for i in range(0,len(Z),500):
    rho=0.5+1j*Z[i:i+500]
    zt+= -2*np.real(np.exp(np.outer(le,rho))/(rho[None,:]*le[:,None])).sum(1)
Ep0=np.diff(li(ed))-0.5*np.diff(li(np.sqrt(ed)))
from scipy.integrate import quad
Et0=np.array([2*C2*quad(lambda x:1/np.log(x)**2,a,b)[0] for a,b in zip(ed[:-1],ed[1:])])
rip=np.diff(zt)/Ep0
mid=np.sqrt(ed[:-1]*ed[1:]); L=np.log(mid); Lc=L-L.mean()
gs=np.arange(5,500.01,0.25)
def scan(cp,ct,sub,beta=0.6):
    Ep=Ep0*(1+rip) if sub else Ep0; Et=Et0*(1+2*rip) if sub else Et0
    y=np.r_[cp/Ep-1,ct/Et-1]; sw=np.r_[np.sqrt(Ep),np.sqrt(Et)]
    w=(mid)**(beta-1); out=[]
    nuis=np.zeros((2*len(L),6)); nuis[:len(L),0]=1; nuis[:len(L),1]=Lc; nuis[:len(L),2]=Lc**2; nuis[len(L):,3]=1; nuis[len(L):,4]=Lc; nuis[len(L):,5]=Lc**2
    for g in gs:
        c=np.cos(g*L); s=np.sin(g*L)
        X=np.c_[np.r_[2*w*c,4*w*c],np.r_[2*w*s,4*w*s],nuis]
        A=X*sw[:,None]; coef,*_=np.linalg.lstsq(A,y*sw,rcond=None); cov=np.linalg.inv(A.T@A)
        out.append((np.hypot(coef[0],coef[1]),np.sqrt((cov[0,0]+cov[1,1])/2)))
    return np.array(out)   # amplitude in units of the forced ripple (forced = 1)
res={}
r=scan(cp,ct,True); sig=r[:,0]/r[:,1]; i=np.argmax(sig)
res['real, zeros subtracted']=dict(max_sigma=float(sig[i]),at=float(gs[i]),amp=float(r[i,0]),median_se=float(np.median(r[:,1])),forced_excluded_sigma_min=float(((1-r[:,0])/r[:,1]).min()))
np.save('experiments/boost_real.npy',r)
rc=scan(cp,ct,False); sc=rc[:,0]/rc[:,1]; top=np.argsort(-sc)[:6]
res['control, no subtraction: top peaks']=[(float(gs[k]),float(sc[k])) for k in top]
np.save('experiments/boost_control.npy',rc)
rng=np.random.default_rng(7); pl={}
for g0 in [14.13,73.5,300.0]:
    w=mid**(-0.4)*np.cos(g0*L)
    sp=rng.poisson(Ep0*(1+rip)*(1+2*w)); st=rng.poisson(Et0*(1+2*rip)*(1+4*w))
    rr=scan(sp,st,True); s2=rr[:,0]/rr[:,1]; j=np.argmax(s2); pl[g0]=dict(found=float(gs[j]),sigma=float(s2[j]),amp=float(rr[j,0]))
res['planted beta 0.6']=pl
for k,v in res.items(): print(k,':',v,flush=True)
json.dump(res,open('experiments/boost.json','w'),indent=1)
