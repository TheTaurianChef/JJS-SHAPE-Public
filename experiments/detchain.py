import math
from math import gcd
def chain(a,b,n):
    N=a*a+b*b; t=2*a; U=[0,1]
    for k in range(n): U.append(t*U[-1]-N*U[-2])
    return U
alphas=[(a,b) for a in range(1,60) for b in range(1,a) if gcd(a,b)==1 and (a+b)%2==1]
alphas.sort(key=lambda ab: ab[0]**2+ab[1]**2)
def bareiss(M):
    M=[r[:] for r in M]; n=len(M); sign=1; prev=1
    for k in range(n-1):
        if M[k][k]==0:
            sw=next((i for i in range(k+1,n) if M[i][k]!=0),None)
            if sw is None: return 0
            M[k],M[sw]=M[sw],M[k]; sign=-sign
        for i in range(k+1,n):
            for j in range(k+1,n):
                M[i][j]=(M[i][j]*M[k][k]-M[i][k]*M[k][j])//prev
        prev=M[k][k]
    return sign*M[n-1][n-1]
def vp(x,p):
    e=0
    while x%p==0: x//=p; e+=1
    return e
if __name__=="__main__":
 for m in [8,16,24,32,48]:
     rows=[chain(a,b,m)[1:m+1] for a,b in alphas[:m]]
     D=abs(bareiss(rows))
     if D==0: print(m,'det = 0'); continue
     logD=math.log(D)
     had=sum(0.5*math.log(sum(x*x for x in r)) for r in rows)
     forced=0.0; detail=[]
     for p in [3,5,7,11,13]:
         if p*p-1<m:
             pred=m-(p*p-1); act=vp(D,p)
             forced+=pred*math.log(p); detail.append(f'{p}: predicted>={pred} actual {act}')
     print(f'm={m}: log|det|={logD:.0f}  Hadamard size bound={had:.0f}  forced lower bound={forced:.1f}')
     print('     ', '; '.join(detail))
