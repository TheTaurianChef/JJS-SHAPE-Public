import numpy as np, json
Nn=51
th=np.zeros(Nn,dtype=object); 
for x in range(-8,9):
    if x*x<Nn: th[x*x]+=1
def power(k):
    r=np.zeros(Nn,dtype=object); r[0]=1
    for _ in range(k):
        new=np.zeros(Nn,dtype=object)
        for i in range(Nn):
            if r[i]:
                for j in range(Nn-i):
                    if th[j]: new[i+j]+=r[i]*th[j]
        r=new
    return r
divs=lambda n:[d for d in range(1,n+1) if n%d==0]
r4=power(4); r8=power(8); r24=power(24)
e4=[0]+[8*sum(d for d in divs(n) if d%4) for n in range(1,Nn)]
e8=[0]+[16*sum((-1)**(n+d)*d**3 for d in divs(n)) for n in range(1,Nn)]
# Ramanujan tau via Delta = q prod (1-q^n)^24
D=np.zeros(Nn,dtype=object); D[1]=1
for n in range(1,Nn):
    for _ in range(24):
        D[n:]=D[n:]-D[:Nn-n].copy() if False else D[n:]
P=np.zeros(Nn,dtype=object); P[0]=1
for n in range(1,Nn):
    for _ in range(24):
        P[n:]=P[n:]-P[:Nn-n]
tau=np.zeros(Nn,dtype=object); tau[1:]=P[:Nn-1]
from fractions import Fraction as F
s11=lambda n: sum((-1)**(n+d)*d**11 for d in divs(n))
eis24=[0]+[F(16,691)*s11(n) for n in range(1,Nn)]
full24=[0]+[F(16,691)*s11(n)+F(128,691)*((-1)**(n-1)*259*tau[n]-512*(tau[n//2] if n%2==0 else 0)) for n in range(1,Nn)]
res=dict(k4_exact=all(r4[n]==e4[n] for n in range(1,Nn)),k8_exact=all(r8[n]==e8[n] for n in range(1,Nn)),
 k24_eisenstein_alone_exact=all(r24[n]==eis24[n] for n in range(1,Nn)),k24_with_tau_exact=all(r24[n]==full24[n] for n in range(1,Nn)),
 tau_first=[int(t) for t in tau[1:8]],
 k24_cusp_share=[float((r24[n]-eis24[n])/r24[n]) for n in (1,2,3,5,10,20,50)])
print(res); json.dump(res,open('experiments/thetalift.json','w'),indent=1)
