import sympy as sp, json
ps = list(sp.primerange(2, 24))[:9]
E = [(p**3 + 1)**(k + 1) for k, p in enumerate(ps)]
M = sp.Matrix(3, 3, E); d = M.det()
print("primes:", ps)
for i in range(3): print("  ", [f"{float(M[i, j]):.3e}" if M[i, j] > 10**6 else int(M[i, j]) for j in range(3)])
print("box values as (p^3+1)^position:", [f"({p}^3+1)^{k+1}" for k, p in enumerate(ps)])
print("determinant digits:", len(str(abs(d))), "sign", sp.sign(d))
f = sp.factorint(abs(d), limit=10**6); print("small factors of |det|:", {k: v for k, v in f.items() if k < 10**6}, "| leftover cofactor digits:", len(str(abs(d)//sp.prod([k**v for k, v in f.items() if k < 10**6]))))
ev = M.evalf(30).eigenvals(); print("levels (eigenvalues):", [sp.N(e, 6) for e in ev])
Ms = (M + M.T)/2; print("symmetric version levels:", [sp.N(e, 6) for e in Ms.evalf(30).eigenvals()])
json.dump(dict(primes=ps, det=str(d)), open('box3.json', 'w'))
