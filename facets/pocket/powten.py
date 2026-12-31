import gmpy2, json, time
from collections import Counter
from sympy import primerange
SP=list(primerange(3,200000))
def spf(n):
    for p in SP:
        if pow(10,n,p)==(-7 if False else None): pass
    return None
def small_factor(n,c):
    for p in SP:
        if (pow(10,n,p)+c)%p==0 and 10**min(n,6)+c!=p: return p
    return None
res=[];t0=time.time();N=0
for n in range(1,3000):
    a=gmpy2.mpz(10)**n+7; b=a+2
    pa=gmpy2.is_prime(a); pb=gmpy2.is_prime(b)
    fa=None if pa else small_factor(n,7); fb=None if pb else small_factor(n,9)
    res.append((n,bool(pa),bool(pb),fa,fb)); N=n
    if time.time()-t0>520: break
twins=[r[0] for r in res if r[1] and r[2]]
print("tested n = 1 ..",N)
print("twin hits n:",twins)
print("+7 prime at n:",[r[0] for r in res if r[1]][:40])
print("+9 prime at n:",[r[0] for r in res if r[2]][:40])
ca=Counter(r[3] for r in res if not r[1]); cb=Counter(r[4] for r in res if not r[2])
print("smallest factor of 10^n+7 when composite:",ca.most_common(10))
print("smallest factor of 10^n+9 when composite:",cb.most_common(10))
# rules: which residues of n mod 6 kill each side via 7/13
for side,c,k in (("+7",7,3),("+9",9,4)):
    for p in (7,11,13,17,19,23,29,31,37):
        per=gmpy2.mpz(0)
        o=[m for m in range(1,200) if pow(10,m,p)==1][0]
        kill=[m for m in range(o) if (pow(10,m,p)+c)%p==0]
        if kill: print(f"10^n{side} divisible by {p} exactly when n mod {o} in {kill}")
json.dump(dict(N=N,res=res,twins=twins),open("experiments/powten.json","w"))
