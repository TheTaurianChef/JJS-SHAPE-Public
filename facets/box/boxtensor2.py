import numpy as np, math
exec(open('boxmirror.py').read().split("def D(u)")[0])
for k in (1, 2, 3):
    def D(u, k=k):
        u = np.asarray(u, complex); E = (np.exp(u[..., None, None]*Lk) + np.exp(-u[..., None, None]*Lk))**k
        return np.linalg.det(E)
    T = 60.0
    def count(a, b, n=800000):
        z = np.concatenate([a + 1e-4j + (b - a)*np.linspace(0, 1, n), b + 1j*(1e-4 + (T - 1e-4)*np.linspace(0, 1, n)),
                            b + 1j*T - (b - a)*np.linspace(0, 1, n), a + 1j*(T - (T - 1e-4)*np.linspace(0, 1, n))])
        ph = np.unwrap(np.angle(D(z))); return (ph[-1] - ph[0])/(2*math.pi)
    print(f"square^{k}: zeros within 0.001 of the line: {count(-1e-3, 1e-3):.0f} | within 0.0001: {count(-1e-4, 1e-4):.0f}", flush=True)
