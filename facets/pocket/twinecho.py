import gmpy2, json, random
from sympy import primerange
random.seed(1)
P=list(primerange(3,2_000_000)); S=set(P)
tw=lambda n: gmpy2.is_prime(n) and (gmpy2.is_prime(n-2) or gmpy2.is_prime(n+2))
def odd(n):
    while n%2==0: n//=2
    return n
upper=[p for p in P if p-2 in S and p<1_000_000]; lower=[p-2 for p in upper]
# non-twin primes with matching residue mod 210, for baseline
nontw={}
for p in P:
    if p<1_000_000 and p-2 not in S and p+2 not in S: nontw.setdefault(p%210,[]).append(p)
import bisect
def match(k):
    L=nontw.get(k%210)
    if not L: return None
    i=bisect.bisect_left(L,k); i=min(max(i,0),len(L)-1); return L[i]
seeds=list(primerange(3,100)); out={}
for name,ks in (("upper twin",upper),("lower twin",lower)):
    n=pr=tm=bn=bpr=btm=0
    for q in seeds:
        for k in ks:
            b=match(k)
            if b is None: continue
            m=odd(q*k+1); n+=1
            if gmpy2.is_prime(m): pr+=1; tm+=tw(m)
            mb=odd(q*b+1); bn+=1
            if gmpy2.is_prime(mb): bpr+=1; btm+=tw(mb)
    out[name]=dict(cases=n, echo_prime=pr/n, echo_twin=tm/n, base_prime=bpr/bn, base_twin=btm/bn, twin_share_of_primes=tm/max(pr,1), base_twin_share=btm/max(bpr,1))
    print(name, {k:(round(v,4) if isinstance(v,float) else v) for k,v in out[name].items()}, flush=True)
# small cases, like Jason's example
ex=[(q,k,odd(q*k+1)) for q in (3,5,7,11,13) for k in upper[:6]]
out["examples"]=[(q,k,m,bool(gmpy2.is_prime(m)),bool(tw(m))) for q,k,m in ex]
small=out["examples"]; print("small cases (seeds 3-13, first 6 twins): twin echoes", sum(e[4] for e in small),"of",len(small))
json.dump(out,open("experiments/twinecho.json","w"),indent=1)
