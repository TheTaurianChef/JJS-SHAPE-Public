"""Jason's forks: F(s) = prod_p sqrt(1 + p^(s-4)) (= normalised prod sqrt(p^3 + p^(s-1)) / p^(3/2)).
Check F^2 = zeta(4-s)/zeta(8-2s) where the product converges, then locate the forks of the continued function."""
import mpmath as mp, numpy as np, json
mp.mp.dps=20
def primes(n):
    s=np.ones(n+1,bool); s[:2]=0
    for i in range(2,int(n**.5)+1):
        if s[i]: s[i*i::i]=0
    return np.nonzero(s)[0]
P=[int(p) for p in primes(200000)]
out={}
for s in (mp.mpf('1.5'), mp.mpc('1.0','10'), mp.mpc('2.0','25')):
    prod=mp.fprod([1+mp.power(p,s-4) for p in P]); exact=mp.zeta(4-s)/mp.zeta(8-2*s)
    out[str(s)]=float(abs(prod/exact-1)); print('s =',s,' product vs zeta(4-s)/zeta(8-2s): rel diff',mp.nstr(abs(prod/exact-1),3))
# forks of the whole = zeros/poles of F^2 = zeta(4-s)/zeta(8-2s): zeros of zeta(4-s) at s = 4 - rho (Re 3.5 if RH),
# poles at zeros of zeta(8-2s): s = 4 - rho/2 (Re 3.75). Per-prime columns at Re 4: does F^2 vanish there?
col=[mp.mpc(4, (2*k+1)*mp.pi/mp.log(2)) for k in range(3)]
for c in col: print('per-prime-2 column point',mp.nstr(c,6),' |F^2| =',mp.nstr(abs(mp.zeta(4-c)/mp.zeta(8-2*c)),6))
forks=[(float(4-mp.re(mp.zetazero(k))), float(mp.im(mp.zetazero(k)))) for k in range(1,6)]
for k,(x,y) in enumerate(forks,1):
    s=mp.mpc(x,-y); print('fork',k,'at s =',round(x,3),'- i',round(y,4),' |F^2| =',mp.nstr(abs(mp.zeta(4-s)/mp.zeta(8-2*s)),3))
json.dump(dict(check=out,forks=forks),open('experiments/forks.json','w'),indent=1)
