"""Follow-up to levinson.py: longer mollifiers (theta up to 1.2, i.e. past the proof range theta < 4/7) and a scan of
Q(x) = 1 + q1 x, to see how far the symmetric mollifier's kappa bound climbs at T = 1000-1200 when length is free.
Usage: python3 levinson_long.py"""
import math, json, numpy as np
exec(open('levinson.py').read().split('out = {}')[0].split('"""', 2)[2])
out = {}
print("theta  y      best q1   kappa bound (best Q linear)   Levinson q1 = -1")
for theta in (0.5, 0.6, 0.8, 1.0, 1.2):
    M = Mvals(theta); best = None
    for q1 in np.arange(-3.0, 0.01, 0.25):
        I = float(np.mean(np.abs(Vvals(q1)*M)**2)); k = 1 - math.log(I)/R
        if best is None or k > best[1]: best = (q1, k)
    kl = 1 - math.log(float(np.mean(np.abs(Vvals(-1.0)*M)**2)))/R
    out[theta] = dict(best_q1=best[0], kappa=best[1], levinson=kl)
    print(f"{theta:4.1f}  {int(T**theta):6d}  {best[0]:+.2f}     {best[1]:+.3f}                       {kl:+.3f}", flush=True)
json.dump(out, open('levinson_long.json', 'w'), indent=1)
