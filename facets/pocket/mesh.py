# Turned meshes (Jason Viera Sr.'s idea): walks on (Z/p)^2 whose layers move along lines, stacked vs turned (23 Dec 2026)
import numpy as np, json
def v(x,q):
    if x==0: return None
    c=0
    while x%q==0: x//=q; c+=1
    return c
out={}
for p in (3,5,7):
    dirs=[(1,0)]+[(k,1) for k in range(p)]          # the p+1 directions (lines through the origin)
    def walk(seq):
        P=np.zeros((p,p),dtype=object); P[0,0]=1; rows=[]
        for L,d in enumerate(seq,1):
            Q=np.zeros((p,p),dtype=object)
            for x in range(p):
                for y in range(p):
                    c=P[x,y]
                    if c:
                        for t in range(1,p): Q[(x+t*d[0])%p,(y+t*d[1])%p]+=c
            P=Q; N=int(P[0,0]); E=p*p*N-(p-1)**L
            rows.append((L,N,E,abs(E).bit_length(),v(E,p),v(E,2),v(E,p-1) if p-1>1 else None))
        return rows
    Lmax=16
    stacked=walk([dirs[0]]*Lmax)
    turned=walk([dirs[L%len(dirs)] for L in range(Lmax)])
    print(f'\n== p = {p}: grid of {p*p} points, mesh = line minus origin ({p-1} holes), {p+1} directions')
    print('   L | STACKED: error (bits, v_p, v_2)            | TURNED: error (bits, v_p, v_2)            | main term bits')
    for a,b in zip(stacked,turned):
        L=a[0]
        print(f'  {L:2d} | {a[2]:+16d} ({a[3]:2d}b, {a[4]}, {a[5]}) | {b[2]:+16d} ({b[3]:2d}b, {b[4]}, {b[5]}) | {((p-1)**L).bit_length()}')
    out[p]=dict(stacked=stacked,turned=turned)
json.dump(out,open('mesh.json','w'),default=str)
