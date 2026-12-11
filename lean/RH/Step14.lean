import Mathlib

/-! Check 14: points on the sphere x² + y² + z² = 1 mod p.
The count is p·(p + 1) for split primes (p ≡ 1 mod 4) and p·(p − 1) for inert primes
(p ≡ 3 mod 4), so p always divides it. Here verified by kernel computation for p = 3, 5, 7, 11, 13. -/

def spherePts (p : ℕ) [NeZero p] : ℕ :=
  (Finset.univ.filter (fun v : ZMod p × ZMod p × ZMod p => v.1^2 + v.2.1^2 + v.2.2^2 = 1)).card

theorem sphere_3 : spherePts 3 = 3 * (3 - 1) := by decide
theorem sphere_5 : spherePts 5 = 5 * (5 + 1) := by decide
theorem sphere_7 : spherePts 7 = 7 * (7 - 1) := by decide
set_option maxRecDepth 100000 in
theorem sphere_11 : spherePts 11 = 11 * (11 - 1) := by decide
set_option maxRecDepth 100000 in
theorem sphere_13 : spherePts 13 = 13 * (13 + 1) := by decide

theorem sphere_divisible :
    3 ∣ spherePts 3 ∧ 5 ∣ spherePts 5 ∧ 7 ∣ spherePts 7 ∧ 11 ∣ spherePts 11 ∧ 13 ∣ spherePts 13 := by
  rw [sphere_3, sphere_5, sphere_7, sphere_11, sphere_13]; decide

#print axioms sphere_divisible
