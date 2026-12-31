import gmpy2, json, time
from sympy import primerange
from sympy.ntheory import pollard_rho
SP=list(primerange(2,10**6))
def spf(n):
    for p in SP:
        if n%p==0: return p
    for s in range(1,4):
        f=pollard_rho(int(n),seed=s,max_steps=200000)
        if f: return min(f,n//f)
    return "big (none below 1,000,000)"
P=gmpy2.mpz(1); misses=[]; opens=[]; t0=time.time()
for p in primerange(2,2000):
    P*=p
    if p<3: continue
    lo,hi=P-1,P+1; a,b=gmpy2.is_prime(lo),gmpy2.is_prime(hi)
    if a and b: opens.append(int(p)); continue
    if len(misses)<12:
        misses.append(dict(p=int(p),gate=str(P) if P<10**15 else f"{gmpy2.num_digits(P)}-digit",
             minus=("prime" if a else spf(int(lo)) if P<10**40 else spf_small(lo) if False else None),
             plus=("prime" if b else None)))
        m=misses[-1]
        if not a and m["minus"] is None: m["minus"]=spf(int(lo))
        if not b: m["plus"]=spf(int(hi))
print("gates that open (twins) for P up to 2000:",opens)
for m in misses: print(m)
json.dump(dict(opens=opens,misses=misses),open("experiments/gates.json","w"),indent=1,default=str)
