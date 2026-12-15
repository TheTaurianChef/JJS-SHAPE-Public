"""Borger's Frobenius on Z (2026-12-15, Jason Viera Sr.: "leverage" the Frobenius family; Borger lambda-rings).
On Z the unique Lambda-structure has every psi_p = identity (Borger 2009: F_1 := Z with this structure). Being fixed by
Frobenius 'mod p' is Fermat's little theorem: p | x^p - x for EVERY integer x -- free, like Stepanov's a^q = a.
Question: is the SECOND order free too? Count x <= N with p^2 | x^p - x (i.e. Buium's delta_p x = (x - x^p)/p is 0 mod p).
Usage: python3 fermat_orders.py"""
import json
N = 100000; out = {}
print("share of integers x <= 100000 that are Frobenius-fixed to order k at p, i.e. p^k | x^p - x")
for p in (3, 5, 7, 11, 13):
    row = {}
    for k in (1, 2, 3):
        m = p**k
        row[k] = sum(1 for x in range(1, N+1) if (pow(x, p, m) - x) % m == 0)/N
    out[p] = row
    print(f"   p = {p:2d}: order 1: {row[1]:.3f}   order 2: {row[2]:.4f} (1/p = {1/p:.4f})   order 3: {row[3]:.5f} (1/p^2 = {1/p**2:.5f})")
json.dump(out, open('fermat_orders.json', 'w'), indent=1)
