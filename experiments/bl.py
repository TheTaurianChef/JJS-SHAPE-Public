import mpmath as mp, json
mp.mp.dps=60
def L(n,f):
    return mp.diff(lambda s: s**(n-1)*f(s), 1, n)/mp.factorial(n-1)
def logs(s): return mp.log(s)
def lpi(s): return -s/2*mp.log(mp.pi)
def lgam(s): return mp.loggamma(s/2)
def lz(s):
    if s==1: return mp.mpf(0)
    return mp.log((s-1)*mp.zeta(s))
li=json.load(open('li.json'))
out=[]
for n in range(1,21):
    inf=L(n,logs)+L(n,lpi)+L(n,lgam)
    # closed form check
    cf=1-n/mp.mpf(2)*(mp.euler+mp.log(mp.pi)+2*mp.log(2))+sum(mp.binomial(n,j)*(-1)**j*(1-mp.mpf(2)**-j)*mp.zeta(j) for j in range(2,n+1))
    fin=L(n,lz)
    lam=inf+fin
    out.append((n,float(inf),float(cf),float(fin),float(lam),li[n-1][2]))
    print(n, mp.nstr(inf,8), mp.nstr(cf,8), mp.nstr(fin,8), mp.nstr(lam,10), round(li[n-1][2],6))
json.dump(out,open('bl.json','w'))
