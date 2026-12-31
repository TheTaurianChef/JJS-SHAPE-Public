import gmpy2, json, time, numpy as np
from gmpy2 import mpz, iroot, is_prime, next_prime
def prev_prime(n):
    n-=1
    while n>1 and not is_prime(n): n-=1
    return n
def smooth(ps, lim):
    out=[mpz(1)]
    for p in ps:
        new=[]
        for x in out:
            y=x
            while y<=lim: new.append(y); y*=p
        out=new
    return out
def three_consec(x):
    if x<105: return None
    r=iroot(x,3)[0]
    # middle prime c satisfies a<c<b, a*c*b=x, so c is the prime nearest r: try primes just below and above r
    c=next_prime(r-1) if r>2 else mpz(3)
    for cand in (c, prev_prime(c)):
        if cand<5: continue
        a=prev_prime(cand); b=next_prime(cand)
        if a*cand*b==x: return (int(a),int(cand),int(b))
    return None
res={}; t0=time.time()
for q,ps,lim in [(3,[2,3],mpz(10)**60),(5,[2,3,5],mpz(10)**45),(7,[2,3,5,7],mpz(10)**30)]:
    S=smooth(ps,lim); hits=[]
    for s in S:
        if s%q: continue
        t=three_consec(s-1)
        if t: hits.append([*t, int(s)])
    res[q]={"limit":"1e%d"%len(str(lim)[1:]),"smooth_numbers_checked":len(S),"seeds_that_land_on_q":hits}
# brute force check of the method for small seeds
N=3_000_000; s=np.ones(N,bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
P=np.flatnonzero(s); brute={3:[],5:[],7:[]}
for i in range(2,len(P)-1):
    a,c,b=int(P[i-1]),int(P[i]),int(P[i+1]); n=a*c*b+1
    while n%2==0: n//=2
    m=n
    for r,q in ((3,3),(5,5),(7,7)):
        while m%r==0: m//=r
        if m==1 and n%q==0: brute[q].append(c); break
res["brute_force_seeds_below_3e6"]=brute; res["seconds"]=round(time.time()-t0)
print(json.dumps(res,indent=1)); json.dump(res,open("experiments/landon.json","w"),indent=1)
