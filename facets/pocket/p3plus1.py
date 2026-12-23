# p^3 + 1: points of the Hermitian curve x^(p+1)+y^(p+1)+z^(p+1)=0 over F_(p^2) (and F_(p^4)) (Jason Viera Sr. & Claude)
import itertools
def field(p,k):
    # F_(p^k) as polynomials mod an irreducible of degree k over F_p; elements = tuples
    def irred(f):
        for a in itertools.product(range(p),repeat=k):
            pass
        return True
    # find irreducible monic of degree k by brute force root/factor test (k = 2 or 4)
    def mulpoly(a,b,mod):
        r=[0]*(2*k-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b): r[i+j]=(r[i+j]+x*y)%p
        for d in range(2*k-2,k-1,-1):
            c=r[d]
            if c:
                for i in range(k): r[d-k+i]=(r[d-k+i]-c*mod[i])%p
        return tuple(r[:k])
    elems=list(itertools.product(range(p),repeat=k))
    for mod in itertools.product(range(p),repeat=k):
        one=tuple([1]+[0]*(k-1)); zero=tuple([0]*k)
        # irreducible iff field: every nonzero element has an inverse
        mul=lambda a,b:mulpoly(a,b,mod)
        ok=True
        for a in elems[1:]:
            if not any(mul(a,b)==one for b in elems): ok=False;break
        if ok: return elems,mul,one,zero
def power(a,n,mul,one):
    r=one
    for _ in range(n): r=mul(r,a)
    return r
for p in (2,3,5,7):
    for k in (2,4):
        if p**k>2500: continue
        E,mul,one,zero=field(p,k)
        add=lambda a,b:tuple((x+y)%p for x,y in zip(a,b))
        pw={a:power(a,p+1,mul,one) for a in E}
        # projective points: normalize first nonzero coordinate to 1
        cnt=0
        for x in E:
            for y in E:
                for z in E:
                    v=(x,y,z)
                    first=next((c for c in v if c!=zero),None)
                    if first!=one: continue
                    if add(add(pw[x],pw[y]),pw[z])==zero: cnt+=1
        q=p; g=p*(p-1)//2
        pred= q**3+1 if k==2 else q**4+1+2*g*q**2
        print(f'p={p} over F_{p}^{k}: points {cnt}  (p^3+1 = {p**3+1}; maximal-curve formula {pred})')
