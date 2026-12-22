import sympy as sp, mpmath as mp, json
mp.mp.dps = 80
ps = list(sp.primerange(2, 24))[:9]; E = [(p**3 + 1)**(k + 1) for k, p in enumerate(ps)]
M = sp.Matrix(3, 3, E); d = M.det(); print("det =", d)
A = mp.matrix([[mp.mpf(int(M[i, j])) for j in range(3)] for i in range(3)])
ev = mp.eig(A)[0]; print("levels:", [mp.nstr(e, 6) for e in ev])
S = (A + A.T)/2; print("symmetric version levels:", [mp.nstr(e, 6) for e in mp.eigsy(S)[0]])
print("det mod 9:", d % 9, "| det mod 8:", d % 8, "| det mod 7:", d % 7, "| every entry divisible by its p+1:", all(E[k] % (p+1) == 0 for k, p in enumerate(ps)))
json.dump(dict(primes=ps, det=str(d)), open('box3.json', 'w'))
