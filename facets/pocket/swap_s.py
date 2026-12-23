# Start the sum at x = s: R(s) = sum_n p^-n (n+s)^(p-2). Then the mirror is s <-> 1-s (with p <-> 1/p).
# One base alone is not mirror-symmetric, so also test the mirrored pair M(s) = R(s) +- R(1-s) (Jason Viera Sr. & Claude, 23 Dec 2026)
import sympy as sp
s=sp.symbols('s')
def R(k,z):
    out=s**k/(1-z)
    for j in range(1,k+1): out+=sp.binomial(k,j)*s**(k-j)*sp.expand_func(sp.polylog(-j,z))
    return sp.expand(out)
def fmt(rs): return ', '.join(f'{c.real:.3f}{c.imag:+.3f}i' for c in sorted(rs,key=lambda c:(c.imag,c.real)))
for p in (3,5,7,11,13,17):
    k=p-2; r=R(k,sp.Rational(1,p))
    single=[complex(x) for x in sp.Poly(r,s).nroots()]
    out=f'p={p:2d}  start at s, base 1/p alone: zeros {fmt(single)}\n'
    for sign,name in ((1,'R(s)+R(1-s)'),(-1,'R(s)-R(1-s)')):
        m=sp.expand(r+sign*r.subs(s,1-s))
        if m==0: out+=f'      {name}: identically zero\n'; continue
        zs=[complex(x) for x in sp.Poly(m,s).nroots()]
        on=sum(abs(c.real-0.5)<1e-9 for c in zs)
        out+=f'      {name}: {len(zs)} zeros, ON the line {on}: {fmt(zs)}\n'
    print(out,end='')
