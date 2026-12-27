import json
N=100002; spf=list(range(N+1))
for i in range(2,int(N**.5)+1):
    if spf[i]==i:
        for j in range(i*i,N+1,i):
            if spf[j]==j: spf[j]=i
def D(n):  # Leibniz with D(p)=p^3+1: D(n) = n * sum over prime factors (with multiplicity) of (p^3+1)/p
    from fractions import Fraction
    s=Fraction(0); m=n
    while m>1: p=spf[m]; s+=Fraction(p**3+1,p); m//=p
    return n*s
isp=lambda k: k>1 and spf[k]==k
ok_twin=0; twins=0; false_hits=0; mod12=set(); first=[]
for m in range(6,N-1,6):
    v=D((m-1)*(m+1)) if False else (m-1)*D(m+1)+(m+1)*D(m-1)
    f=2*m**4+2*m-2; tw=isp(m-1) and isp(m+1)
    if tw:
        twins+=1; ok_twin+= v==f; mod12.add(int(v)%12)
        if len(first)<6: first.append((m-1,m+1,int(v)))
    elif v==f: false_hits+=1
res=dict(twin_middles=twins,formula_holds_on_twins=ok_twin,formula_holds_on_non_twins=false_hits,twin_D_mod_12=sorted(mod12),first_twins=first)
print(res); json.dump(res,open('experiments/cubederiv.json','w'),indent=1)
