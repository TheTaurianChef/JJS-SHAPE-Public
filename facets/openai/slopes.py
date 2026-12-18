"""Isolating a coefficient by slope (OpenAI ERH sec 2.7, eqs mixed-degree, separated-degree, degree-rays).
F(X) = 1 + pX + X^2. [X^2] F(X)^2 = 1 + p^2 + 1: only the middle splitting 1+1 is divisible by p^2.
Give each copy its own direction (X -> X*Y_i): the monomial X^m * prod Y_i^1 can only come from taking pX from every copy,
so its coefficient is p^m: every factor supplies one power of p ("one tag per factor")."""
import sympy as sp
p, X = sp.symbols('p X')
F = lambda x: 1 + p * x + x ** 2
print("[X^2] F(X)^2          =", sp.expand(F(X) ** 2).coeff(X, 2))
Y = sp.symbols('Y1:6')
for m in (2, 3, 4, 5):
    prod = F(X)
    for i in range(m - 1): prod *= F(X * Y[i])
    e = sp.expand(prod)
    plain = sp.expand(F(X) ** m).coeff(X, m)
    sep = e.coeff(X, m)
    for i in range(m - 1): sep = sep.coeff(Y[i], 1)
    print(f"m={m}: [X^{m}] F(X)^{m} = {sp.factor(plain)}   |   [X^{m} Y1..Y{m-1}] F(X) prod F(X Y_i) = {sp.factor(sep)}")
