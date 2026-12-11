import mpmath as mp, time, json
mp.mp.dps=20
t=time.time(); Z=[]
K=1500
for k in range(1,K+1): Z.append(mp.zetazero(k).imag)
print('zeros',time.time()-t, Z[-1])
T=Z[-1]
res=[]
for n in range(1,21):
    s=mp.mpf(0)
    for g in Z:
        rho=mp.mpc(0.5,g)
        s+=2*mp.re(1-(1-1/rho)**n)
    tail=n**2*(mp.log(T/(2*mp.pi))+1)/(2*mp.pi*T)
    res.append((n,float(s),float(s+tail)))
lam1=1+mp.euler/2-mp.log(4*mp.pi)/2
print('lambda1 exact',lam1)
for r in res: print(r)
json.dump(res,open('li.json','w'))
