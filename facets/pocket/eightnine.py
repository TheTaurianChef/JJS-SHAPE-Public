# Do 8 and 9 live in every prime? Universal divisors of p^k - 1 (Jason Viera Sr. & Claude, 23 Dec 2026)
import math
from fractions import Fraction
from sympy import bernoulli, factorint
lim=10**6; s=bytearray([1])*(lim+1); s[:2]=b'\0\0'
for i in range(2,int(lim**.5)+1):
    if s[i]: s[i*i::i]=bytearray(len(s[i*i::i]))
P=[p for p in range(17,lim+1) if s[p]]
print(' k   gcd of p^k - 1 over primes 17 < p < 10^6     factored          denominator of B_k/(2k)')
for k in range(1,13):
    g=0
    for p in P:
        g=math.gcd(g,pow(p,k)-1)
        if g<=2 and k%2==0: break
    den=Fraction(bernoulli(k))/ (2*k) if k%2==0 else None
    print(f'{k:2d}   {g:>10d}                                 {factorint(g)}   {den.denominator if den is not None else "-"}')
print('\np^6 - 1 for the first primes past 7:',[(p,(p**6-1)//504,(p**6-1)%504) for p in (11,13,17,19,23,29,31)])
print('p^2 - 1 mod 24 and p^6 - 1 mod 504 fail for any prime 11 <= p < 10^6?',
      sum((p*p-1)%24 for p in [11,13]+P), sum((p**6-1)%504 for p in [11,13]+P))
