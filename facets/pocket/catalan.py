# Jason's 8 -> 9: consecutive perfect powers, and p^3 + 1 as a perfect power (Jason Viera Sr. & Claude, 23 Dec 2026)
import math
N=10**12
pw=set()
for e in range(2,41):
    b=2
    while b**e<=N: pw.add(b**e); b+=1
pw=sorted(pw); cons=[(a,b) for a,b in zip(pw,pw[1:]) if b-a==1]
print(f'perfect powers up to 10^12: {len(pw)}; consecutive pairs: {cons}')
def is_power(n):
    for e in range(2,int(math.log2(n))+1):
        r=round(n**(1/e))
        for c in (r-1,r,r+1):
            if c>1 and c**e==n: return (c,e)
    return None
lim=10**6; sieve=bytearray([1])*(lim+1); sieve[:2]=b'\0\0'
for i in range(2,int(lim**.5)+1):
    if sieve[i]: sieve[i*i::i]=bytearray(len(sieve[i*i::i]))
hits=[(p,p**3+1,is_power(p**3+1)) for p in range(2,lim+1) if sieve[p] and is_power(p**3+1)]
print(f'primes p < 10^6 with p^3 + 1 a perfect power: {hits}')
