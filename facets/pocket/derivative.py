import numpy as np, json
th=lambda x: x/2*np.log(x/(2*np.pi))-x/2-np.pi/8+1/(48*x)
def ad(n):
    s=0; m=n; p=2
    while p*p<=m:
        while m%p==0: s+=n//p; m//=p
        p+=1
    if m>1: s+=n//m
    return s
C={'theta/12':lambda n: th(n)/12,'jump of theta /12':lambda n:(th(n+1)-th(n))/12,'n log n / 24 (theta main part)':lambda n:n*np.log(n)/24,"arithmetic derivative (p'=1)":lambda n: float(ad(n))}
pairs=[(2,3),(2,5),(3,5),(6,5),(2,15),(3,10)]
res={}; rows=[]
for k,D in C.items():
    errs={}
    for a,b in pairs:
        lhs=D(a*b); rhs=a*D(b)+b*D(a); errs[f'{a}x{b}']=float((lhs-rhs)/lhs)
    big=[(a,b) for a in range(2,31) for b in range(2,31)]
    e_all=[abs((D(a*b)-(a*D(b)+b*D(a)))/D(a*b)) for a,b in big]
    res[k]=dict(first_three=errs,median_abs_error_2_to_30=float(np.median(e_all)))
    print(k,{q:round(v,3) for q,v in errs.items()},'median 2..30: %.3f'%np.median(e_all))
res['arithmetic derivative of twin products']={f'{p}x{p+2}':ad(p*(p+2)) for p in [3,5,11,17,29,41]}
print(res['arithmetic derivative of twin products'])
json.dump(res,open('experiments/derivative.json','w'),indent=1)
