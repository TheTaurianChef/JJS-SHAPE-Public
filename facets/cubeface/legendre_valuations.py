"""Total p-adic valuations v_p(I) of the Legendre-reduced integrals (companion to legendre_reducer.py). Usage: python3 legendre_valuations.py (run inside facets/cubeface)"""
exec(open('legendre_reducer.py').read().split('rows = []')[0])
from sympy import Rational
def vq(q,p): return vp(abs(q.p),p)-vp(q.q,p)
for m in (1,2,3):
    D=Dm(m)
    print('m',m,'v_p of D_m(0):',[vq(D.eval(0),p) for p in P], ' D_m(1/2)?',[vq(D.eval(Rational(1,2)),p) for p in P])
    for n in (2,8,32):
        I=integral01(legendre(n)*D); print('   n',n,'v_p(I):',[vq(I,p) for p in P])
    # integral of D_m alone times x^j: where does divisibility go
    c = D.all_coeffs()[::-1]
    print('   min v_5 over coefficients of D_m:', min(vq(Rational(ci),5) for ci in c if ci!=0))
