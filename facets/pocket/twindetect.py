import numpy as np, json
N=10**8+2
s=np.ones(N+1,bool); s[:2]=False; s[4::2]=False
for i in range(3,int(N**.5)+1,2):
    if s[i]: s[i*i::2*i]=False
tw=np.flatnonzero(s[:-2]&s[2:]); tw=tw[(tw>=10**4)&(tw<10**8)]+1  # middles
del s
C2=0.6601618; edges=np.logspace(4,8,2001); c,_=np.histogram(tw,edges)
from scipy.integrate import quad
E=np.array([2*C2*quad(lambda x:1/np.log(x)**2,a,b)[0] for a,b in zip(edges[:-1],edges[1:])])
mid=np.sqrt(edges[:-1]*edges[1:]); L=np.log(mid)
print('twins',len(tw),'count/expected',c.sum()/E.sum())
gs=np.arange(5,500.01,0.25)
def fit(counts,beta):
    w=(mid/1e4)**(beta-1); y=counts/E-1; sw=np.sqrt(E)  # Poisson weights
    out=[]
    for g in gs:
        X=np.c_[w*np.cos(g*L),w*np.sin(g*L),np.ones_like(L),L-L.mean()]
        A=X*sw[:,None]; b=y*sw
        coef,*_=np.linalg.lstsq(A,b,rcond=None); cov=np.linalg.inv(A.T@A)
        amp=np.hypot(coef[0],coef[1]); se=np.sqrt((cov[0,0]+cov[1,1])/2)
        out.append((amp,se))
    return np.array(out)
res={'twins':int(len(tw))}
rng=np.random.default_rng(5)
for beta,pred in [(0.75,4*1e4**-0.25),(0.6,4*1e4**-0.4)]:
    r=fit(c,beta); i=np.argmax(r[:,0]/r[:,1])
    res[f'beta {beta}']=dict(forced_amplitude=pred,real_max_amp=float(r[:,0].max()),real_max_sigma=float((r[:,0]/r[:,1]).max()),at_gamma=float(gs[i]),typical_se=float(np.median(r[:,1])))
    # plant
    pl={}
    for g0 in [14.13,73.5,300.0]:
        lam=E*(1+pred*(mid/1e4)**(beta-1)*np.cos(g0*L)); cc=rng.poisson(lam)
        rr=fit(cc,beta); j=np.argmax(rr[:,0]/rr[:,1]); pl[g0]=dict(found_gamma=float(gs[j]),amp=float(rr[j,0]),sigma=float(rr[j,0]/rr[j,1]))
    res[f'beta {beta}']['planted']=pl
    print(beta,res[f'beta {beta}'],flush=True)
    np.save(f'experiments/twindetect_{beta}.npy',r)
json.dump(res,open('experiments/twindetect.json','w'),indent=1)
