# A pocket theta lift: Brandt-style matrices on the 7 form classes of discriminant -71 (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json
D=-71
def reduce(f):
    a,b,c=f
    while True:
        if c<a or (c==a and b<0): a,b,c=c,-b,a
        elif b>a or b<=-a:
            k=(a-b)//(2*a); b,c=b+2*k*a, a*k*k+b*k+c  # translate b into (-a, a]
        else: break
    if a==c and b<0: b=-b
    if a==-b: b=a
    return (a,b,c)
forms=sorted({reduce((a,b,(b*b-D)//(4*a))) for a in range(1,10) for b in range(-a+1,a+1) if (b*b-D)%(4*a)==0})
h=len(forms); print('reduced forms of disc -71:',forms,' class number',h)
def egcd(a,b):
    if b==0: return (1,0,a) if a>=0 else (-1,0,-a)
    x,y,g=egcd(b,a%b); return (y,x-(a//b)*y,g)
def compose(f,g):  # Gauss composition (Cohen, Algorithm 5.4.7)
    a1,b1,c1=f;a2,b2,c2=g
    if a1>a2: a1,b1,c1,a2,b2,c2=a2,b2,c2,a1,b1,c1
    s=(b1+b2)//2; n=b2-s
    if a2%a1==0: y1=0; d=a1
    else:
        u,v,d=egcd(a2,a1); y1=u
    if s%d==0: y2=-1; x2=0; d1=d
    else:
        u2,v2_,d1=egcd(s,d); x2=u2; y2=-v2_
    v1=a1//d1; v2=a2//d1; r=(y1*y2*n-x2*c2)%v1
    b3=b2+2*v2*r; a3=v1*v2; c3=(c2*d1+r*(b2+v2*r))//v1
    return reduce((a3,b3,c3))
def inv(f): return reduce((f[0],-f[1],f[2]))
idx={f:i for i,f in enumerate(forms)}
def r(f,n):
    a,b,c=f; cnt=0; X=int(math.isqrt(4*c*n//(-D)))+2
    for x in range(-X,X+1):
        # a x^2 + b x y + c y^2 = n
        Y=int(math.isqrt(4*a*n//(-D)))+2
        for y in range(-Y,Y+1):
            if a*x*x+b*x*y+c*y*y==n: cnt+=1
    return cnt
# group check
e=forms[0]; assert all(compose(f,inv(f))==e for f in forms)
def T(n):
    M=np.zeros((h,h),dtype=object)
    for i,fi in enumerate(forms):
        for j,fj in enumerate(forms):
            M[i,j]=r(compose(inv(fi),fj),n)//2
    return M
split=[p for p in range(3,200) if all(p%q for q in range(2,int(p**.5)+1)) and pow(D%p,(p-1)//2,p)==1]
print('split primes (both ideal-pieces present):',split[:12])
p,q=split[0],split[1]; Tp,Tq,Tpq=T(p),T(q),T(p*q)
print(f'T({p}) =');print(Tp)
print(f'chaining composes: T({p})T({q}) == T({p*q})?', (Tp.dot(Tq)==Tpq).all())
# chain: product of T(p_i) over the first m split primes
out=[];P=np.identity(h,dtype=object)
for m,pp in enumerate(split[:16],1):
    P=P.dot(T(pp))
    ent=np.array(P,dtype=float); row=ent[0]; avg=row.mean()
    g=0
    for x in P.flatten(): g=math.gcd(g,int(x))
    dev=np.abs(row-avg).max()/avg
    out.append(dict(m=m,p=pp,total=float(row.sum()),gcd=g,unevenness=float(dev)))
    print(f'chain of {m:2d} lifts (last p={pp:3d}): weight per row {row.sum():.0f} (= 2^{m}: {row.sum()==2**m}), gcd of all entries {g}, unevenness {dev:.3f}')
json.dump(out,open('pocket.json','w'),indent=1)
