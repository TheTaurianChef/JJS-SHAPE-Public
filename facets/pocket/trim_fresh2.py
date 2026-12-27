import numpy as np, json, gzip
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return s
S=primes(2000005); P=np.nonzero(S[:2000000])[0]; p=P[(P>=2000)&S[np.minimum(P+2,2000004)]].astype(float); q=p+2
m=np.sqrt(p*q); w=np.log(p*q+1)/np.sqrt(m); o=np.argsort(m); m,w=m[o],w[o]; sp=np.log(m); dl=np.diff(np.log(m)); thr=np.radians(77.5)
print('twin gears:',len(m))
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
zz=np.loadtxt(gzip.open('data/highzeros/hz_1e6.txt.gz'))[:1500,0]; TT=np.random.default_rng(7).uniform(zz.min(),zz.max(),3000)
def run(mode,seed=None):
    r=np.random.default_rng(seed)
    def Wm(t):
        out=np.empty(len(t))
        for i,tt in enumerate(t):
            if mode=='all': k=slice(None)
            else:
                d=np.mod(tt*dl+np.pi,2*np.pi)-np.pi; kk=np.r_[np.abs(d)<thr,True]
                if mode=='random': n=int(kk.sum()); kk=np.zeros(len(m),bool); kk[r.choice(len(m),n,replace=False)]=True
                k=kk
            out[i]=(w[k]*np.cos(tt*sp[k])).sum()
        return out
    return auc(Wm(zz),Wm(TT))
a_all=run('all'); print('keep all',round(a_all,4),flush=True)
res={'all':a_all}
if a_all>0.55:
    a_w=run('wrapped'); rr=[run('random',s) for s in range(10)]
    res.update(wrapped=a_w,random_mean=float(np.mean(rr)),random_sd=float(np.std(rr)))
    print(f'in-step trim {a_w:.4f} | random drop {np.mean(rr):.4f} +- {np.std(rr):.4f} -> {(a_w-np.mean(rr))/np.std(rr):+.1f} spreads')
else: print('keep-all is deaf here: untestable')
json.dump(res,open('experiments/trim_fresh2.json','w'),indent=1)
