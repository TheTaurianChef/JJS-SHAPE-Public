"""Control: is it twin-ness, or just primes coming in close pairs? Compare twin (gap 2), cousin (gap 4), sexy (gap 6) and
gap-8 pair primes, plus lonely primes, all size-matched, primes 200..30000."""
import numpy as np, json
import sys; sys.argv=['x','200']; exec(open('experiments/twins.py').read().split('R={')[0])
S=primes(30010); P=np.nonzero(S)[0]; P=P[(P>=200)&(P<=30000)]
def pairset(g): return np.array([p for p in P if (S[p-g] or S[p+g])])
sets={'twin (gap 2)':pairset(2),'cousin (gap 4)':pairset(4),'sexy (gap 6)':pairset(6),'gap 8':pairset(8),'gap 12':pairset(12)}
lone=np.array([p for p in P if not (S[p-2] or S[p+2] or S[p-4] or S[p+4] or S[p-6] or S[p+6])])
n=min(len(v) for v in sets.values()); n=min(n,len(lone)); print('using',n,'primes per set')
def take(arr): idx=np.round(np.linspace(0,len(arr)-1,n)).astype(int); return arr[idx]
out={}
for k,v in list(sets.items())+[('no partner within 6',lone)]:
    sub=take(v); out[k]=dict(auc=score(sub)['all'],mean=int(sub.mean())); print(f"{k:22s} AUC {out[k]['auc']:.4f}  mean size {out[k]['mean']}")
json.dump(out,open('experiments/twins2.json','w'),indent=1)
