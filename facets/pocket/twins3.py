"""Is the twin advantage just two near-identical wheels adding up? Tests (primes 200..30000):
(a) twins, lower member only (no doubled wheels) vs lonely, same count and size;
(b) fake pairs: lonely primes plus the composite p+2 as an extra wheel."""
import sys, numpy as np, json
sys.argv=['x','200']; exec(open('experiments/twins.py').read().split('R={')[0])
low=np.array([p for p in P if S[p+2]])          # lower member of each twin pair
lonely=np.array([p for p in P if not (S[p-2] or S[p+2])])
n=len(low)
def nearest(src,targets):
    used=np.zeros(len(src),bool); out=[]
    for p in targets:
        free=np.nonzero(~used)[0]; j=free[np.argmin(np.abs(src[free]-p))]; used[j]=True; out.append(src[j])
    return np.array(out)
lon_n=nearest(lonely,low)
half=lon_n[::2]; fake=np.sort(np.r_[half,half+2])[:n]
twin_both=np.sort(np.r_[low[::2],low[::2]+2])[:n]
res={}
for k,v in (('twins: lower member only',low),('lonely, matched',lon_n),('twin pairs, both members',twin_both),('fake pairs: lonely p plus composite p+2',fake)):
    res[k]=score(v)['all']; print(f"{k:42s} {res[k]:.4f}  (n={len(v)}, mean {int(v.mean())})")
json.dump(res,open('experiments/twins3.json','w'),indent=1)
# residue control: twin lower members are all 5 mod 6, upper all 1 mod 6
up=np.array([p for p in P if S[p-2]])
for r,tw,name in ((5,low,'lower twins (5 mod 6)'),(1,up,'upper twins (1 mod 6)')):
    L=np.array([p for p in lonely if p%6==r]); m=nearest(L,tw)
    a,b=score(tw)['all'],score(m)['all']; res[name]=a; res['lonely '+str(r)+' mod 6']=b
    print(f"{name:26s} {a:.4f} | lonely same residue {b:.4f}")
json.dump(res,open('experiments/twins3.json','w'),indent=1)
