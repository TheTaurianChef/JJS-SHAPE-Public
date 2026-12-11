import Mathlib

open Polynomial

/-- The primorial shape: in a regular n-gon, the chords to the corners of the sub-polygon with
d sides multiply to Φ_d(1). A prime-sided sub-polygon gives exactly p; a sub-polygon whose side
count is not a prime power gives exactly 1. -/
theorem prime_subpolygon (p : ℕ) [Fact p.Prime] : eval 1 (cyclotomic p ℤ) = p := by
  simp

theorem composite_subpolygon (n : ℕ) (h1 : n ≠ 1) (hn : ¬ IsPrimePow n) :
    eval 1 (cyclotomic n ℤ) = 1 :=
  eval_one_cyclotomic_of_not_isPrimePow h1 hn

#print axioms prime_subpolygon
#print axioms composite_subpolygon
