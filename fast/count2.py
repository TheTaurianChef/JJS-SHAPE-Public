import numpy as np, math
exec(open('count.py').read().split("P9=")[0])
P10=[2,3,5,7,11,13,17,19,23,29]
for (a,b,g) in [(1,1,1),(0.5,1,3),(0.5,2,3)]:
    for P in ([2,3,5,7,11,13,17,19,23],P10):
        E=engine(P,a,b,g)
        c=(E[:100]@Z[:100])/(E[:100]@E[:100]); s=c*E          # scale tuned on zeros 1-100 only
        loc=2*math.pi/np.log(Z/(2*math.pi))
        tr=np.median(np.abs(s[:100]-Z[:100])/loc[:100]); ho=np.median(np.abs(s[100:200]-Z[100:200])/loc[100:200])
        # count check: how many scaled levels below T vs Riemann-von Mangoldt
        Ts=[50,100,200,300]; cnt=[int((s<T).sum()) for T in Ts]; rv=[round(RvM(T)) for T in Ts]
        print(f'a={a} b={b} g={g} {len(P)} primes: miss on tuned zeros {tr:.1f}, on new zeros 101-200 {ho:.1f} spacings | levels below T=50,100,200,300: {cnt} vs zeros {rv}')
