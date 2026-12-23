# The constant p^2 - 1, pi^2 and 12 (Jason Viera Sr. & Claude, 23 Dec 2026)
import math, numpy as np
lim=10**6; s=bytearray([1])*(lim+1); s[:2]=b'\0\0'
for i in range(2,int(lim**.5)+1):
    if s[i]: s[i*i::i]=bytearray(len(s[i*i::i]))
P=[p for p in range(2,lim+1) if s[p]]
prod=1.0
for p in P: prod*=1-1/p/p
print(f'(1) product of (1 - 1/p^2) over primes < 10^6 = {prod:.7f};  6/pi^2 = {6/math.pi**2:.7f}')
bad=[p for p in P if p>=5 and (p*p-1)%24]
print(f'(2) primes 5 <= p < 10^6 with p^2 - 1 NOT a multiple of 24: {len(bad)}  (p^2-1 = (p-1)(p+1): two neighbouring evens -> 8 | ., one of three neighbours -> 3 | .)')
print('    p+1 divides 24 exactly for p =',[p for p in P if 24%(p+1)==0])
# (3) turned meshes, exact law per prime: E_p(L) = (p^2-1) (p-1)^k (-1)^(L-k), k = L/(p+1) full turns; relative error r_p = E_p / (p-1)^L
L=24
print(f'(3) turned meshes, L = {L} layers (a whole number of full turns for p = 2, 3, 5, 7, 11, 23):')
tot=1.0
for p in (3,5,7,11,23):
    k=L//(p+1); E=(p*p-1)*(p-1)**k*(-1)**(L-k); main=(p-1)**L
    tot*=1+E/main
    print(f'    p={p:2d}: error {E:+d}  = (p^2-1)/24 = {(p*p-1)//24 if p>3 else "-"} x 24 x (p-1)^{k};  error / divisor = {(p*p-1)}  ; relative to main {E/main:.2e}')
print(f'    walking on all these primes at once (CRT): home share / even share = {tot:.12f}  (relative error {tot-1:.2e})')
