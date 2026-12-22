import numpy as np, math, json
exec(open('eulergrow.py').read().split("out = {}")[0])
T = 60.0
def count(N, a, b, n=200000):
    z = np.concatenate([a + 0.05j + (b - a)*np.linspace(0, 1, n), b + 1j*(0.05 + (T - 0.05)*np.linspace(0, 1, n)),
                        b + 1j*T - (b - a)*np.linspace(0, 1, n), a + 1j*(T - (T - 0.05)*np.linspace(0, 1, n))])
    ph = np.unwrap(np.angle(N(z))); return round((ph[-1] - ph[0])/(2*math.pi))
bands = [(-4, 0), (0, 0.4), (0.4, 0.6), (0.6, 1.0), (1.0, 4)]
out = {}
for tag in (2, 'J', 3, 4, 5):
    ps, N, n = make(tag); c = [count(N, a, b) for a, b in bands]; tot = sum(c)
    out[str(tag)] = dict(bands=c, total=tot)
    name = 'Jason 3x3' if tag == 'J' else f'{n}x{n}'
    print(f"{name:10s} ({len(ps)} primes): zeros 0<t<60 by real part  <0: {c[0]} | 0-0.4: {c[1]} | 0.4-0.6: {c[2]} | 0.6-1: {c[3]} | >1: {c[4]} | total {tot} | share within 0.1 of 1/2: {100*c[2]/max(tot,1):.1f}%", flush=True)
json.dump(out, open('eulergrow2.json', 'w'), indent=1)
