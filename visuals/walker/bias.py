# Chebyshev's bias seen by the walker: at theta = 90 deg, heading at prime p is (p-2)*90, so p = 3 mod 4 heads north,
# p = 1 mod 4 heads south. Fraction of checkpoints with the walker north of its start, real vs fakes.
import numpy as np, json
exec(open('walk.py').read().split('Ns = [')[0])
Ns = np.unique(np.logspace(3, 7, 400).astype(int))
th = np.radians(90)
def ys(pr):
    return np.imag(endpoints(pr, th, Ns))
yr = ys(P); fr = [np.mean(ys(fake()) > 0) for _ in range(20)]
print('real: north of start at', f'{np.mean(yr > 0):.1%}', 'of 400 checkpoints 1e3..1e7; fakes:', [f'{v:.0%}' for v in fr])
th = np.radians(40); e = endpoints(P, th, Ns); ang = np.degrees(np.angle(e)) % 360
print('theta 40: real endpoint angle at checkpoints (deg) quartiles', np.percentile(ang, [10, 50, 90]).round(0))
json.dump(dict(real_north=float(np.mean(yr > 0)), fakes_north=fr), open('bias.json', 'w'))
