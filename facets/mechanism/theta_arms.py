import mpmath as mp, json
mp.mp.dps=30
circle=lambda n: min(n%10,10-n%10)+1
NMAX=60
pieces={c:[n for n in range(1,NMAX) if circle(n)==c] for c in range(1,7)}
print('circle -> numbers that land on it (first few) and the last digit of their squares:')
for c,ns in pieces.items(): print(' ',c,ns[:6],'squares end in',sorted(set(n*n%10 for n in ns)))
sign={1:0,2:1,3:-1,4:-1,5:1,6:0}            # the 5-note on the circles
def theta_c(c,x): return mp.fsum(mp.e**(-mp.pi*n*n*x/5) for n in pieces[c])
def psi(x): return mp.fsum(sign[c]*theta_c(c,x) for c in (2,3,4,5))
# (a) mirror law
for x in (mp.mpf('0.3'),mp.mpf(1)/7,mp.mpf('0.05')):
    print(f'mirror law at x={float(x):.3f}: psi(1/x) = {mp.nstr(psi(1/x),15)},  sqrt(x) psi(x) = {mp.nstr(mp.sqrt(x)*psi(x),15)}')
# (b) Mellin -> completed L
def Lam(s): return mp.quad(lambda x: psi(x)*(x**(s/2-1)+x**((1-s)/2-1)),[1,3,mp.inf])
chi=[0,1,-1,-1,1]
for s in (mp.mpf(2),mp.mpc(0.5,6.0)):
    direct=(5/mp.pi)**(s/2)*mp.gamma(s/2)*mp.dirichlet(s,chi)
    print(f'Lambda({s}): from the arms {mp.nstr(Lam(s),12)}   direct {mp.nstr(direct,12)}')
# (c) zeros on the line from the arms
ts=[0.5*k for k in range(1,81)]; vals=[mp.re(Lam(mp.mpc(0.5,t))) for t in ts]
zs=[]
for i in range(len(ts)-1):
    if vals[i]*vals[i+1]<0:
        zs.append(float(mp.findroot(lambda t: mp.re(Lam(mp.mpc(0.5,t))),(ts[i],ts[i+1]),solver='bisect' if False else 'anderson')))
heard=json.load(open('hear.json'))['20']['zeros']
print('zeros from the arms (t<40):',[round(z,4) for z in zs])
print('zeros heard from the primes  :',[round(z,4) for z in heard])
m=sum(1 for z in zs if min(abs(z-h) for h in heard)<1e-3); print(f'match {m}/{len(zs)} (arms) vs {len(heard)} (heard)')
json.dump(dict(arms_zeros=zs,heard=heard,match=m),open('theta_arms.json','w'),indent=1)
