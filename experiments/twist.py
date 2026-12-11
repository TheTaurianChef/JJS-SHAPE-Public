import math, cmath
from symlift import a_of, S
P=[p for p in range(3,200) if all(p%d for d in range(2,int(p**.5)+1))]
def half(p):
    # Gaussian half alpha = u + v i with p = u^2+v^2, chosen so alpha + conj(alpha) = a(p)
    a=a_of(p)
    for u in range(-int(p**.5)-1,int(p**.5)+2):
        v2=p-u*u
        if v2>0 and int(round(v2**.5))**2==v2 and 2*u==a: return complex(u,int(round(v2**.5)))
    return None
K=8; worst=0; ok=True
for p in P:
    if p%4!=1: continue
    al=half(p); a=a_of(p); s=S(p,K)
    assert al is not None and abs(abs(al)**2-p)<1e-9
    for k in range(1,K+1):
        # lift coefficient rebuilt from the halves: S_k = (al^(k+1)-conj^(k+1))/(al-conj)
        val=(al**(k+1)-al.conjugate()**(k+1))/(al-al.conjugate())
        ok&= abs(val.real-s[k])<1e-6*max(1,abs(s[k]))
        worst=max(worst,abs(s[k])/((k+1)*p**(k/2)))
print('halves rebuild every lift exactly:',ok)
print('largest |S_k(p)| / ((k+1) p^(k/2)) over split p<200, k<=8:',round(worst,3))
for p in [5,13,17,29,37]:
    al=half(p); print(p,'a(p)=',a_of(p),' half =',al,' |half|^2 =',round(abs(al)**2))
