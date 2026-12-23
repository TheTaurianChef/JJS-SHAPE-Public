# Turning the flower: divisibility from rotating closed walks (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, json, sys
sys.setrecursionlimit(10000)
exec(open('pocket.py').read().split("split=")[0])          # forms, compose, T()
def mpow(A,n):
    R=np.identity(A.shape[0],dtype=object); B=A.copy()
    while n:
        if n&1: R=R.dot(B)
        B=B.dot(B); n>>=1
    return R
def tr(A): return int(sum(A[i,i] for i in range(A.shape[0])))
def vp(x,p):
    if x==0: return 99
    c=0
    while x%p==0: x//=p; c+=1
    return c
out=[]
for name,A in (('T(3) pocket lift',T(3)),('T(3)+T(5) two lifts',T(3)+T(5))):
    print('==',name,'  trace(T) =',tr(A))
    for p in (2,3,5,7):
        prev=tr(A)
        for k in range(1,5):
            cur=tr(mpow(A,p**k)); d=cur-prev
            size=cur.bit_length(); div=vp(d,p)
            print(f'  p={p} k={k}: walks of length {p**k:4d} coming home {str(cur)[:12]+("..." if len(str(cur))>12 else ""):>16}  '
                  f'difference divisible by {p}^{div if div<99 else "inf"}  (need {k})  size {size} bits vs divisibility {div*np.log2(p) if div<99 else 0:.1f} bits')
            out.append(dict(A=name,p=p,k=k,size_bits=size,vp=div))
            prev=cur
    # leak: walks of length p alone (without subtracting the fixed points)
    print('  leak check: trace(T^p) mod p =',[tr(mpow(A,p))%p for p in (2,3,5,7)],' trace(T) mod p =',[tr(A)%p for p in (2,3,5,7)])
json.dump(out,open('turning.json','w'),indent=1)
