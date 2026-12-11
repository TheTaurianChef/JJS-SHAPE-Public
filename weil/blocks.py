import numpy as np, math, scipy.linalg as la
from fixedw import build
for X,N,w in [(210,30,0.002),(210,210,0.002),(500,210,0.0009)]:
    D=list(range(1,X+1)); D_,L,Q,G,U,ph=build(X,w,D)
    K0=G[0,0]; Qn=Q/K0                       # bumps don't overlap: G = K0 * identity
    ints=D_.astype(int); key=np.array([math.gcd(n,N) for n in ints]); classes=sorted(set(key))
    full=la.eigvalsh(Qn)[0]
    Bd=np.zeros_like(Qn); mins=[]
    for c in classes:
        idx=np.where(key==c)[0]; B=Qn[np.ix_(idx,idx)]; Bd[np.ix_(idx,idx)]=B; mins.append((c,len(idx),la.eigvalsh(B)[0]))
    off=np.linalg.norm(Qn-Bd,2)
    print(f'window 1..{X}, shape {N} ({len(classes)} blocks by shared primes), w={w}: whole test {full:+.3e}')
    print('   smallest block value:',min(m for _,_,m in mins).__format__('+.3e'),' largest:',max(m for _,_,m in mins).__format__('+.3e'),'| strength of links between blocks:',f'{off:.3e}')
    print('   blocks (shared part, size, smallest):',' '.join(f'{c}:{n}:{m:.2f}' for c,n,m in mins[:8]),'...')
    print('   sufficient test "every block beats the links":', min(m for _,_,m in mins)>off)
