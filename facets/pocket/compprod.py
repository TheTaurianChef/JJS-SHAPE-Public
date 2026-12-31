import gmpy2, json, time, math
from sympy import isprime
t=[p for p in range(5,200000) if isprime(p) and isprime(p+2)]
hits=[];t0=time.time();n=0;exp=0.0
for a,b in zip(t,t[1:]):
    P=gmpy2.mpz(1)
    for k in range(a+1,b):
        if not gmpy2.is_prime(k): P*=k
    V=P*P+1; n+=1
    if gmpy2.is_prime(V): hits.append((a,b,int(gmpy2.num_digits(V))))
    # chance for a random number of this size that is odd and has no factor below the gap: ~ prod adjustments ignored; plain 1/ln V for reference
    exp+=1/(2*float(gmpy2.num_digits(V))*math.log(10)) *2
    if time.time()-t0>540: break
print("pairs tested:",n,"up to twin",a,"; P^2+1 prime:",len(hits),"; plain random-odd expectation ~%.1f"%exp)
print("first primes:",hits[:8])
json.dump(dict(pairs=n,last=int(a),hits=hits),open("experiments/compprod.json","w"),indent=1)
