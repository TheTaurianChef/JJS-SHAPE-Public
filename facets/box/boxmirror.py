import numpy as np, json, math
ps = [2, 3, 5, 7, 11, 13, 17, 19, 23]
Lk = np.array([(k + 1)*math.log(p**3 + 1) for k, p in enumerate(ps)]).reshape(3, 3)
def D(u):                                     # u array (complex)
    u = np.asarray(u, complex); E = np.exp(u[..., None, None]*Lk) + np.exp(-u[..., None, None]*Lk)
    return np.linalg.det(E)
T = 60.0
t = np.arange(1e-4, T, 4e-4); v = D(1j*t)
print("imag part on the line / real part (should be ~0):", float(np.max(abs(v.imag))/np.max(abs(v.real))))
on = int(np.sum(np.sign(v.real[:-1]) != np.sign(v.real[1:])))
def count(a, b, n=400000):                      # zeros of D in a < Re u < b, 0 < Im u < T (argument principle)
    sides = [a + 1e-4j + (b - a)*np.linspace(0, 1, n), b + 1j*(1e-4 + (T - 1e-4)*np.linspace(0, 1, n)),
             b + 1j*T - (b - a)*np.linspace(0, 1, n), a + 1j*(T - (T - 1e-4)*np.linspace(0, 1, n))]
    z = np.concatenate(sides); ph = np.unwrap(np.angle(D(z))); return (ph[-1] - ph[0])/(2*math.pi)
tot = count(-1.0, 1.0); near = count(-0.01, 0.01)
print(f"zeros with 0 < height < 60: total in |Re u| < 1: {tot:.2f} | within 0.01 of the line: {near:.2f} | exactly on the line (sign changes): {on}")
print(f"share on the line: {on/tot:.3f}; off-line zeros come in mirror pairs u, -u: {tot - on:.0f}")
json.dump(dict(total=float(tot), near=float(near), on_line=on), open('boxmirror.json', 'w'))
