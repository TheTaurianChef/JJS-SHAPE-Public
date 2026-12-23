# The 48 open columns mod 210, squares, turns and flips (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, json, math
M=210; U=[r for r in range(1,M) if math.gcd(r,M)==1]; print('open columns:',len(U))
sq=sorted({r*r%M for r in U}); print('squares of the 48 land on',len(sq),'columns:',sq)
from collections import Counter
print('each square column receives', set(Counter(r*r%M for r in U).values()), 'of the 48')
def order(g):
    k,x=1,g
    while x!=1: x=x*g%M; k+=1
    return k
gens=[g for g in sq if order(g)==len(sq)]; print('square columns that turn through all of them (one ring):',gens)
g=gens[0]; ring=[1]; 
while len(ring)<len(sq): ring.append(ring[-1]*g%M)
print('the ring of squares, turning by x%d:'%g, ring)
def leg(a,p): return 1 if pow(a,(p-1)//2,p)==1 else -1
corner=lambda r:(leg(r,3),leg(r,5),leg(r,7))
cnt=Counter(corner(r) for r in U); print('flip patterns (sign mod 3, 5, 7):',len(cnt),'each holding',set(cnt.values()))
print('squares = all-plus corner?', all(corner(s)==(1,1,1) for s in sq) and cnt[(1,1,1)]==len(sq))
# flips: smallest open column with exactly one minus sign
flips={}
for p,idx in ((3,0),(5,1),(7,2)):
    want=[1,1,1]; want[idx]=-1
    c=[r for r in U if corner(r)==tuple(want)]
    inv=[r for r in c if r*r%M==1]
    flips[p]=dict(any=c[0],involution=inv[0] if inv else None, square_of_first=c[0]*c[0]%M)
print('flips:',flips)
# layout: corner -> ring of 6 (each column = corner rep x ring element)
lay={}
for r in U:
    cr=corner(r)
    lay.setdefault(cr,[]).append(r)
# order each corner's 6 along the ring turn
rep={}
for cr,rs in lay.items():
    base=min(rs); rep[cr]=[base*x%M for x in ring]; assert sorted(rep[cr])==sorted(rs)
# primes to 1e8 by column
N=10**8; s=np.ones(N+1,dtype=bool); s[:2]=False
for p in range(2,int(N**0.5)+1):
    if s[p]: s[p*p::p]=False
P=np.nonzero(s)[0]; P=P[P>7]; col=np.bincount(P%M,minlength=M)
fair=len(P)/48
byc={str(cr):int(sum(col[r] for r in rs)) for cr,rs in lay.items()}
print(f'primes 11..1e8: {len(P)}; fair share per column {fair:.1f}, sqrt {fair**0.5:.1f}')
for cr in sorted(lay,key=lambda c:-sum(c)):
    d=[col[r]-fair for r in rep[cr]]
    print('corner',cr,'(minus signs %d)'%list(cr).count(-1),'mean drift %+.1f'%np.mean(d),' per column',[int(round(x)) for x in d])
sqd=np.mean([col[r]-fair for r in sq]); nsd=np.mean([col[r]-fair for r in U if r not in sq])
print(f'squares drift {sqd:+.1f} vs non-squares {nsd:+.1f} (Chebyshev bias: squares lag)')
json.dump(dict(U=U,sq=sq,ring=ring,g=g,flips=flips,corners={str(k):v for k,v in rep.items()},count={str(r):int(col[r]) for r in U},fair=fair),open('wheel210.json','w'),indent=1)
