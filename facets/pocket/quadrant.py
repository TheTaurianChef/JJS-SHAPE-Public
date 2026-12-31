from sympy import isprime, primerange, nextprime, factorint
import json, time
out={"A_prime_at":[],"B_prime_at":[],"new_seed_always":True,"examples":{}}
prod=1
for p in primerange(2,1001):
    prod*=p
    B=prod+1; A=prod*nextprime(p)+1
    if isprime(B): out["B_prime_at"].append(p)
    if isprime(A): out["A_prime_at"].append(p)
    if p<=31:
        fa=factorint(A, limit=10**6); out["examples"][p]={"A":str(A) if A<10**15 else f"{len(str(A))} digits","A_small_factors":[int(f) for f in fa if f<10**6]}
        if any(f<=nextprime(p) for f in fa): out["new_seed_always"]=False
print(json.dumps(out,indent=1)); json.dump(out,open("experiments/quadrant.json","w"),indent=1)
