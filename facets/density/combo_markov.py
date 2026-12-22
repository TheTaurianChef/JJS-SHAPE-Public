import sys, math, json; sys.path.insert(0, '/home/claude/jjs-shape/facets')
import numpy as np, scipy.linalg as la, pside
w = 1.0
LNa, WTa = pside.primepowers(4000.0); LNa, WTa = LNa.copy(), WTa.copy()
def design(T0):
    n = max(2, int((math.log(T0) - 2*w)/2.3) + 1); g = (math.log(T0) - 2*w)/(n - 1); return np.arange(n)*g
def base(n_):                                      # smallest prime dividing prime power n
    for p in (2, 3, 5, 7):
        if n_ % p == 0: return p
    return 0
def mats(x, T, L, W):
    n = len(x); Pr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            s = abs(x[i]-x[j]); Pr[i, j] = -np.sum(W*(pside.K(L - s, w, T) + (pside.K(L + s, w, T) if s < 2*w else 0*L)))
    return Pr
out = []
print(" T0   k  variant        lam(press)  plain share   squared share   actual fails (plain/sq)")
for T0 in (400, 1000, 1600):
    x = design(T0); n = len(x); m = LNa <= math.log(T0); L, W = LNa[m], WTa[m]
    Nn = np.round(np.exp(L)).astype(int); bp = np.array([base(v) for v in Nn])
    for k in (1, 4):
        Ts = np.linspace(T0, T0 + k*T0, 41)
        for vname, peel in (('plain', ()), ('peel 2,3', (2, 3)), ('peel 2,3,5,7', (2, 3, 5, 7))):
            ex = np.isin(bp, peel); Lr, Wr, Le, We = L[~ex], W[~ex], L[ex], W[ex]
            lam1, lam2, msPr, msF, msX, f1, f2 = [], [], [], [], [], 0, 0
            for T in Ts:
                orig = pside.primepowers; pside.primepowers = lambda M: (L, W)
                try: Q, G = pside.build(x, w, T)
                finally: pside.primepowers = orig
                Pr = mats(x, T, Lr, Wr)                # random (mean-value) part
                Pre = Q - Pr                           # pressure + exact peeled primes
                lam1.append(la.eigvalsh(Pre)[0]); lam2.append(la.eigvalsh(Pre*Pre)[0])
                msPr.append(la.norm(Pr, 2)**2); msF.append(la.norm(Pr)**2); msX.append(la.norm(2*Pre*Pr, 2)**2)
                f1 += la.eigvalsh(Q)[0] < 0; f2 += la.eigvalsh(Q*Q)[0] < 0
            l1, l2 = min(lam1), min(lam2); E1, EF, EX = np.mean(msPr), np.mean(msF), np.mean(msX)
            s1 = E1/l1**2 if l1 > 0 else float('inf')
            s2 = min(EX/(a*l2)**2 + EF/((1 - a)*l2) for a in np.linspace(0.05, 0.95, 91)) if l2 > 0 else float('inf')
            out.append(dict(T0=T0, k=k, variant=vname, lam=l1, share_plain=s1, share_squared=s2, fails_plain=f1/len(Ts), fails_sq=f2/len(Ts)))
            print(f"{T0:5d} {k:2d}  {vname:13s}  {l1:8.3f}    {s1:8.4f}      {s2:8.4f}        {f1/len(Ts):.0%} / {f2/len(Ts):.0%}", flush=True)
json.dump(out, open('combo_markov.json', 'w'), indent=1)
