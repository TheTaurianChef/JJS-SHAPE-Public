"""Twin pair as one gear at its middle sqrt(pq+1) (Jason's equation's piece) vs two wheels, by height."""
import numpy as np, json
z=np.load('data/zeros1500.npy'); z=z[z>20]; rng=np.random.default_rng(31); T=rng.uniform(z.min(),z.max(),20000)
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return s
S=primes(30005)
def auc(a,b):
    allv=np.concatenate([a,b]); r=allv.argsort().argsort()[:len(a)]+1
    return float(1-(r.sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def wsum(t,f,w):
    out=np.zeros(len(t))
    for k in range(0,len(f),400): out+=(w[k:k+400]*np.cos(np.outer(t,f[k:k+400]))).sum(1)
    return out
res={}
for lo,hi in ((200,2000),(2000,30000)):
    p=np.array([q for q in range(lo,hi) if S[q] and S[q+2]],float); q=p+2
    two_f=np.r_[np.log(p),np.log(q)]; two_w=np.r_[np.log(p)/np.sqrt(p),np.log(q)/np.sqrt(q)]
    one_f=np.log(np.sqrt(p*q)); one_w=np.log(p)/np.sqrt(p)+np.log(q)/np.sqrt(q)
    A2z,A2T=wsum(z,two_f,two_w),wsum(T,two_f,two_w); A1z,A1T=wsum(z,one_f,one_w),wsum(T,one_f,one_w)
    row={}
    for a,b in ((20,500),(500,1000),(1000,1500),(1500,1981)):
        m=(z>=a)&(z<b); n=(T>=a)&(T<b)
        row[f'{a}-{b}']=(auc(A2z[m],A2T[n]),auc(A1z[m],A1T[n]))
    res[f'{lo}-{hi}']=row; print(f'twin pairs p {lo}-{hi} ({len(p)} pairs):')
    for k,(x2,x1) in row.items(): print(f'   heights {k:>9}: two wheels {x2:.3f}  one gear at the middle {x1:.3f}')
json.dump(res,open('experiments/middlegear.json','w'),indent=1)
