# The bumps between the zeros (Jason Viera Sr. & Claude, 23 Dec 2026)
# Pure note A = rotated L(1/2+it, chi_5) (real on the line), mirror note B = same with conj character.
# Blend f = a A + (1-a) B. Each bump of A between two neighbouring zeros has a breaking point a_c:
# for a < a_c the blend can no longer keep that bump's sign anywhere -> the two zeros collide and leave the line.
import numpy as np, mpmath as mp, json, time, sys
H = float(sys.argv[1]) if len(sys.argv) > 1 else 1200.0
chi = [0, 1, 1j, -1j, -1]; chib = [0, 1, -1j, 1j, -1]
mp.mp.dps = 15
def Lam(s, c): return (5/mp.pi)**((s+1)/2)*mp.gamma((s+1)/2)*mp.dirichlet(s, c)
s0 = mp.mpc(0.3, 2.1); phi = float(mp.arg(Lam(s0, chi)/Lam(1-s0, chib))/2)   # same rotation as blend.py
def row(t):
    s = complex(0.5, t)
    g = 0.5*t*np.log(5/np.pi) + mp.fp.loggamma((s+1)/2).imag            # phase of the Gamma part
    a = np.exp(1j*(g-phi))*mp.fp.dirichlet(s, chi)
    b = np.exp(1j*(g+phi))*mp.fp.dirichlet(s, chib)
    return a.real, b.real
T = np.arange(1.0, H, 0.02); t0 = time.time()
AB = np.array([row(t) for t in T]); A, B = AB[:, 0], AB[:, 1]
print(f'{len(T)} points in {time.time()-t0:.0f}s', flush=True)
np.save('line.npy', np.c_[T, A, B])

def zeros(f):
    i = np.nonzero(np.sign(f[:-1])*np.sign(f[1:]) < 0)[0]
    return i, T[i]-f[i]*(T[i+1]-T[i])/(f[i+1]-f[i])
iz, z = zeros(A)
bumps = []
for k in range(len(iz)-1):
    j0, j1 = iz[k]+1, iz[k+1]+1
    a_, b_ = A[j0:j1], B[j0:j1]; s = np.sign(a_[len(a_)//2])
    opp = np.maximum(0, -s*b_)                      # how hard the mirror pulls against the bump
    g = opp/(np.abs(a_)+opp)                        # a below this kills the bump at that point
    ac = float(g.min())                             # bump survives while some point holds: a > min g
    p = np.argmax(np.abs(a_))
    mid = (z[k]+z[k+1])/2; gap = (z[k+1]-z[k])*np.log(5*mid/(2*np.pi))/(2*np.pi)
    bumps.append(dict(t=float(mid), gap=float(gap), peak=float(abs(a_[p])), mirror=float(b_[p]*s), a_c=ac))
print(f'{len(z)} zeros of the pure note, {len(bumps)} bumps', flush=True)
json.dump(dict(H=H, zeros=z.tolist(), bumps=bumps), open('bumps.json', 'w'))

# check: predicted surviving zero count vs direct count of the blend's zeros
for a in (1.0, 0.95, 0.9375, 0.9, 0.8, 0.7):
    pred_lost = 2*sum(b['a_c'] > a for b in bumps)
    direct = len(zeros(a*A+(1-a)*B)[1])
    print(f'a={a:.4f}: direct zeros on line {direct}, pure {len(z)}, predicted lost {pred_lost}, actually lost {len(z)-direct}', flush=True)
ac = np.array([b['a_c'] for b in bumps]); tt = np.array([b['t'] for b in bumps])
o = np.argsort(-ac)[:8]
print('weakest bumps (first to break):', [(round(tt[i], 2), round(ac[i], 4), round(bumps[i]['gap'], 3)) for i in o])
