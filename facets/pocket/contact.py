# The Contact flower: three rings on the same closed walks, leaks cancelled first (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json, itertools
exec(open('pocket.py').read().split("split=")[0])
A=T(3)+T(5)                       # two lifts as the steps of a walk
h=A.shape[0]
def mpow(M,n):
    R=np.identity(h,dtype=object); B=M.copy()
    while n:
        if n&1: R=R.dot(B)
        B=B.dot(B); n>>=1
    return R
def tr(M): return int(sum(M[i,i] for i in range(h)))
def mobius(n):
    m,p=1,2
    while p*p<=n:
        if n%p==0:
            n//=p
            if n%p==0: return 0
            m=-m
        p+=1
    return -m if n>1 else m
def primitive(L):  # closed walks of length L with a marked start that are not a repeat of a shorter walk (time-ring leak cancelled)
    return sum(mobius(d)*tr(mpow(A,L//d)) for d in range(1,L+1) if L%d==0)
def vp(x,p):
    if x==0: return 99
    c=0
    while x%p==0: x//=p; c+=1
    return c
# check the class ring: all diagonal entries of A^L equal (sliding round the 7-ring maps walks home to walks home)
print('class ring commutes: diagonal of A^6 =', [mpow(A,6)[i,i] for i in range(h)])
rows=[]
print(' L   closed walks   primitive    promised factor   divisible by L?  by 7?  by 14L/gcd?   size bits  divisibility bits')
for L in list(range(1,13))+[15,16,21,30,42,60]:
    W=tr(mpow(A,L)); P=primitive(L)
    promise=L*7//math.gcd(L,7)
    ok_L=P%L==0; ok_7=P%7==0; ok_all=P%promise==0
    # mirror ring: count palindromic-type fixed walks is messy; test parity of P/(promise)
    q=P//promise if ok_all else None
    divbits=math.log2(promise) + (1 if (q is not None and q%2==0) else 0)
    rows.append(dict(L=L,walks=W,primitive=P,promise=promise,ok=ok_all,size_bits=P.bit_length(),div_bits=divbits))
    print(f'{L:3d} {str(W)[:14]:>14} {str(P)[:12]:>12} {promise:10d}         {str(ok_L):5}         {str(ok_7):5}  {str(ok_all):5}     {P.bit_length():6d}     {divbits:6.1f}')
json.dump(rows,open('contact.json','w'),indent=1,default=str)
