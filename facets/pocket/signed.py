# Rings on a signed count: the cube of 8 classes for disc -420, flips = genus signs (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json, itertools
src=open('pocket.py').read().split("split=")[0].replace('D=-71','D=-420').replace('range(1,10)','range(1,13)')
exec(src)
def leg(a,p):
    a%=p
    return 0 if a==0 else (1 if pow(a,(p-1)//2,p)==1 else -1)
def rep(f):  # a small number coprime to 210 represented by form f
    a,b,c=f
    for x in range(-6,7):
        for y in range(-6,7):
            n=a*x*x+b*x*y+c*y*y
            if n>0 and math.gcd(n,210)==1: return n
genus=[tuple(leg(rep(f),p) for p in (3,5,7)) for f in forms]
print('classes and their cube corner (signs mod 3, 5, 7):'); [print('  ',f,g) for f,g in zip(forms,genus)]
split=[p for p in range(11,300) if all(p%q for q in range(2,int(p**.5)+1)) and pow(-420%p,(p-1)//2,p)==1]
print('split primes:',split[:10])
pats=list(itertools.product((0,1),repeat=3))
def chi(pat,g): return int(np.prod([g[i] if pat[i] else 1 for i in range(3)]))
def v2(x):
    if x==0: return None
    c=0
    while x%2==0: x//=2; c+=1
    return c
out=[]
for steps in ([split[0]],split[:3],split[:5]):
    A=sum(T(p) for p in steps); print('\nsteps = lifts for primes',steps)
    M=np.identity(len(forms),dtype=object)
    for L in range(1,13):
        M=M.dot(A); row=M[0]
        line=f' L={L:2d}  count {int(sum(row)):>14}'
        for pat in pats[1:]:
            E=int(sum(chi(pat,genus[j])*row[j] for j in range(len(forms))))
            d=v2(E); line+=f' | {"".join("357"[i] for i in range(3) if pat[i])}: ' + ('0 (exact cancel)' if E==0 else f'{E:+d} [2^{d}, {abs(E).bit_length()}b]')
            out.append(dict(steps=steps,L=L,pat=pat,E=E,v2=d,bits=abs(E).bit_length()))
        print(line[:400])
json.dump(out,open('signed.json','w'),default=str)
