"""Do the team members fail together? Members: spacings 0.7, 0.8, 0.9 (wobble nets). Y_i(T) = worst knot's downward push
over pressure for member i (a member fails iff Y_i >= 1). Reports: correlation of the Y_i across heights; how often all are
thin together (slack < 2%, < 1%) vs the product of their separate rates (independence); and the team's measured one-sided
share E[(min over hearing members of Y_i)_+^2] against each member's E[(Y_i)_+^2].
Usage: python3 overlap.py"""
import math, numpy as np
import team as TM
members = [(0.70, 9), (0.80, 8), (0.90, 7)]
Ys, Hs = [], []
for d in members:
    s, h = TM.res[d] if d in TM.res else TM.netslack(*d); Ys.append(1 - s); Hs.append(h)
Y = np.array(Ys); H = np.array(Hs)
print("\nOVERLAP of the team (spacings 0.7, 0.8, 0.9), T 1000-1500, 120 heights")
C = np.corrcoef(Y); print(f"  correlation of the members' worst pushes: 0.7-0.8 {C[0,1]:.2f}, 0.7-0.9 {C[0,2]:.2f}, 0.8-0.9 {C[1,2]:.2f}")
for thr in (0.02, 0.01):
    thin = (1 - Y) < thr; each = thin.mean(1); allj = np.all(thin, 0).mean()
    print(f"  slack < {thr*100:g}%: each member {', '.join(f'{e*100:.0f}%' for e in each)}; all three together {allj*100:.1f}% (independence would give {np.prod(each)*100:.2f}%)")
one = [np.mean(np.clip(Y[i], 0, None)**2) for i in range(3)]
Yt = np.where(H, Y, np.inf).min(0); ok = np.isfinite(Yt)
print(f"  one-sided share, each member alone: {', '.join(f'{o:.3f}' for o in one)}; union bound for the team: {sum(one):.3f}")
print(f"  team's own measured share (only heights where every hearing member is pushed): {np.mean(np.clip(Yt[ok], 0, None)**2):.3f}  (hearing at {ok.mean()*100:.0f}% of heights)")
print(f"  a Holder bound using only each member's share: {np.prod(one)**(1/3):.3f}")
