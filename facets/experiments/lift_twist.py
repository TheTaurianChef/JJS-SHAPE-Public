import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import math, numpy as np
exec(open(_os.path.join(_HERE,'lift_stack.py')).read().split('print("D_k')[0])
print("Twisted product: inert primes keep S_k(p) = ±p^(k/2); split primes p = a·ā use the half a^(k+1)")
for x in (10**4,10**6):
    P=[int(p) for p in primes(x) if p>2]
    inert=[p for p in P if p%4==3]; split=[(p,two_squares(p)) for p in P if p%4==1]
    for k in (2,16):
        forced=(k/2)*sum(math.log(p) for p in inert)+sum(((k+1)/2)*math.log(p) for p,_ in split)  # exact divisibility by p, resp. by a^(k+1)
        size=0.0
        for p in inert: size+=(k/2)*math.log(p)
        for p,(a,b) in split: size+=(k+1)*math.log(abs(complex(a,b)))                         # |a^(k+1)| computed directly
        print(f"  x={x:,} k={k}: forced {forced:,.1f}  size {size:,.1f}  gap {size-forced:.2e}")
# what the squeeze then says about the primes: both sides equal the same prime sum, so the inequality is an identity
