import math
from symlift import S
from detchain import bareiss, vp
P=[p for p in range(3,400) if all(p%d for d in range(2,int(p**.5)+1))]
for m in [6,10,16,24,32]:
    cols=P[:m]
    M=[[S(p,m)[i] for p in cols] for i in range(m)]
    D=bareiss(M)
    if D==0: print(m,'det = 0'); continue
    D=abs(D); logD=math.log(D)
    had=sum(0.5*math.log(sum(M[i][j]**2 for i in range(m))) for j in range(m))  # column lengths
    own=sum(vp(D,p)*math.log(p) for p in cols)
    inert=[p for p in cols if p%4==3]; split=[p for p in cols if p%4==1]
    vi=sum(vp(D,p) for p in inert); vs=sum(vp(D,p) for p in split)
    print(f'm={m:>2}: log|det|={logD:8.1f}  Hadamard={had:8.1f}  explained by the column primes={own:8.1f} ({100*own/logD:4.1f}%)  powers: inert {vi}, split {vs}')
