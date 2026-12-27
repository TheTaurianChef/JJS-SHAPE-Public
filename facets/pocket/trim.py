import numpy as np, json
exec(open('experiments/logpx.py').read().split('res={}')[0])
o=np.argsort(m); m,w=m[o],w[o]; sp=np.log(m); dl=np.r_[np.diff(np.log(m)),np.inf]   # step to next gear (last gear: drop never via wrap)
thr=np.radians(77.5); rng=np.random.default_rng(61)
def Wmask(t,mode):
    out=np.empty(len(t)); kept=np.empty(len(t))
    for i,tt in enumerate(t):
        step=tt*dl
        if mode=='all': k=np.ones(len(m),bool)
        elif mode=='unwrapped': k=step<thr
        elif mode=='wrapped': d=np.mod(step+np.pi,2*np.pi)-np.pi; k=np.abs(d)<thr; k[-1]=True
        out[i]=(w[k]*np.cos(tt*sp[k])).sum(); kept[i]=k.mean()
    return out,kept
res={}
for mode in ('all','unwrapped','wrapped'):
    a,ka=Wmask(z,mode); b,kb=Wmask(T,mode); res[mode]=(auc(a,b),float(ka.mean())); print(f'{mode:10s} AUC {res[mode][0]:.4f}   gears kept on average {100*res[mode][1]:.1f}%')
    if mode!='all':
        # random control keeping the same number per height
        def Wr(t,kept):
            out=np.empty(len(t))
            for i,tt in enumerate(t):
                n=int(round(kept[i]*len(m))); k=rng.choice(len(m),n,replace=False) if n>0 else np.array([],int)
                out[i]=(w[k]*np.cos(tt*sp[k])).sum()
            return out
        rc=auc(Wr(z,ka),Wr(T,kb)); res[mode+'_random_control']=rc; print(f'   random drop, same count: AUC {rc:.4f}')
json.dump(res,open('experiments/trim.json','w'),indent=1)
