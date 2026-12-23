# The trail: facets for curves -- explicit-formula bounds from nonnegative trig polynomials (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, math, json
from scipy.optimize import linprog
print('(1) the single facet f = 1 + cos(theta), zero at the centre theta = pi:')
for p in (2,3,5,7,11):
    Q=p*p; g=p*(p-1)//2; c=0.5; s=math.sqrt(Q)
    B=(g+c*s+c/s)/(c/s)
    print(f'   p={p:2d}: Q={Q:3d}, genus {g:3d}: bound N <= {B:.4f};  p^3+1 = {p**3+1}  (Hermitian curve has exactly that)')
th=np.linspace(0,math.pi,1801)
def best(Q,g,m):
    # variables x = [s, d_1..d_m] >= 0 ; f = s + 2 sum d_k cos k th >= 0 ; sum d_k Q^{-k/2} = 1 ; minimize s g + sum d_k Q^{k/2} + 1
    A_ub=-np.column_stack([np.ones_like(th)]+[2*np.cos(k*th) for k in range(1,m+1)]); b_ub=np.zeros_like(th)
    A_eq=[[0]+[Q**(-k/2) for k in range(1,m+1)]]; b_eq=[1]
    cost=[g]+[Q**(k/2) for k in range(1,m+1)]
    r=linprog(cost,A_ub=A_ub,b_ub=b_ub,A_eq=A_eq,b_eq=b_eq,bounds=[(0,None)]*(m+1),method='highs')
    x=r.x; f=x[0]+2*sum(x[k]*np.cos(k*th) for k in range(1,m+1))
    zero=th[np.argmin(f)]
    return r.fun+1, zero, x
print('\n(2) best facet of degree m (linear programming); Weil bound = Q + 1 + 2 g sqrt(Q):')
out=[]
for Q in (4,9,25):
    for g in (1,3,10,30,100,1000):
        w=Q+1+2*g*math.sqrt(Q)
        row=[f'Q={Q:2d} g={g:4d}: Weil {w:8.1f}']
        for m in (1,2,4,8):
            B,z,x=best(Q,g,m); row.append(f'm={m}: {B:8.1f} (facet zero at {z/math.pi:.2f} pi)')
            out.append(dict(Q=Q,g=g,m=m,bound=B,zero=z))
        print('   '+' | '.join(row))
json.dump(out,open('trail.json','w'))
