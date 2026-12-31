import gmpy2, math, json, time
from sympy import isprime
tw=[p for p in range(3,20000) if isprime(p) and isprime(p+2)]
R=gmpy2.mpz(1); used=set(); rows=[]; t0=time.time()
for k,p in enumerate(tw,1):
    R*=p*(p+2); used|={p,p+2}
    a,b=gmpy2.is_prime(R-2),gmpy2.is_prime(R+2)
    d=gmpy2.num_digits(R)
    base=2/(d*math.log(10))                      # random odd number
    boost=1.0
    for q in used: boost*=1/(1-1/q)
    rows.append((k,int(p),int(d),bool(a),bool(b),base,base*boost))
    if time.time()-t0>500: break
hm=[r for r in rows if r[3]]; hp=[r for r in rows if r[4]]
E_rand=sum(2*r[5] for r in rows); E_boost=sum(2*r[6] for r in rows)
print("steps",len(rows),"last twin",rows[-1][1],"R has",rows[-1][2],"digits")
print("R-2 prime at steps:",[(r[0],r[1]) for r in hm][:12])
print("R+2 prime at steps:",[(r[0],r[1]) for r in hp][:12])
print("both at once:",[(r[0],r[1]) for r in rows if r[3] and r[4]])
print("primes found %d; random-odd expectation %.1f; with the Euclid boost %.1f"%(len(hm)+len(hp),E_rand,E_boost))
json.dump(dict(rows=rows),open("experiments/twincompound.json","w"))
