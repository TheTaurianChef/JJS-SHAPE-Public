# All zeros at the centre: Hermitian curve vs an ordinary elliptic curve (Jason Viera Sr. & Claude, 23 Dec 2026)
import math, json, numpy as np
ps=[p for p in range(5,5000) if all(p%q for q in range(2,int(p**.5)+1))]
ang=[]
for p in ps:
    sq=[0]*p
    for x in range(p): sq[x*x%p]+=1
    N=1+sum(sq[(x*x*x+x+1)%p] for x in range(p))     # points of y^2 = x^3 + x + 1 over F_p (with infinity)
    a=p+1-N
    if (4*(1)**3+27)%p==0: continue
    th=math.acos(max(-1,min(1,a/(2*math.sqrt(p)))))
    ang.append((p,a,th))
print(f'ordinary curve: {len(ang)} primes; |a_p| <= 2 sqrt p every time (Hasse): {all(abs(a)<=2*math.sqrt(p) for p,a,_ in ang)}')
h,_=np.histogram([t for _,_,t in ang],bins=10,range=(0,math.pi))
st=[ (2/math.pi)*( (b-a)/2 - (math.sin(2*b)-math.sin(2*a))/4 )*len(ang) for a,b in zip(np.linspace(0,math.pi,11)[:-1],np.linspace(0,math.pi,11)[1:])]
print('angles in 10 bins:',h.tolist()); print('Sato-Tate law     :',[round(x) for x in st])
for p in (2,3,5,7):
    g=p*(p-1)//2; print(f'Hermitian curve p={p}: genus {g}, all {2*g} zeros at angle pi (value -{p}); N_1 = p^3+1 = {p**3+1}, N_2 = {p**4+1-2*g*p*p}')
json.dump(dict(ordinary=[(p,a,t) for p,a,t in ang]),open('centre.json','w'))
