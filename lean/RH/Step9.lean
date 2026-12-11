import Mathlib

open Finset

/-- Inert half: for p ≡ 3 (mod 4), the curve y² = x³ − x has exactly p affine points,
so p + 1 points with the point at infinity, and a = 0. -/
theorem curve_points_inert (p : ℕ) [hp : Fact p.Prime] (h3 : p % 4 = 3) :
    (#{(x, y) : ZMod p × ZMod p | y ^ 2 = x ^ 3 - x} : ℤ) = p := by
  have hF : ringChar (ZMod p) ≠ 2 := by
    rw [ZMod.ringChar_zmod_n]; omega
  have hneg : quadraticChar (ZMod p) (-1) = -1 := by
    rw [quadraticChar_neg_one_iff_not_isSquare, FiniteField.isSquare_neg_one_iff, ZMod.card]
    omega
  rw [quadraticChar_card_sqrts_comp hF (fun x : ZMod p => x ^ 3 - x), ZMod.card]
  -- the mirror x ↦ −x flips the sign of x³ − x, and −1 is not a square
  have hsum : ∑ x : ZMod p, quadraticChar (ZMod p) (x ^ 3 - x) = 0 := by
    have hflip : ∑ x : ZMod p, quadraticChar (ZMod p) (x ^ 3 - x) =
        -∑ x : ZMod p, quadraticChar (ZMod p) (x ^ 3 - x) := by
      calc ∑ x : ZMod p, quadraticChar (ZMod p) (x ^ 3 - x)
          = ∑ x : ZMod p, quadraticChar (ZMod p) ((-x) ^ 3 - (-x)) :=
            (Fintype.sum_equiv (Equiv.neg _) _ _ (fun _ => rfl)).symm
        _ = ∑ x : ZMod p, quadraticChar (ZMod p) (-1) * quadraticChar (ZMod p) (x ^ 3 - x) := by
            refine sum_congr rfl (fun x _ => ?_)
            rw [← map_mul]; congr 1; ring
        _ = -∑ x : ZMod p, quadraticChar (ZMod p) (x ^ 3 - x) := by
            rw [hneg]; simp
    linarith
  rw [hsum]; ring

/-- Split half, the one-line squares step: if p = u² + v² with v ≠ 0, then (2u)² < 4p,
that is |2u| < 2√p. -/
theorem split_squares_step (p u v : ℤ) (hp : p = u ^ 2 + v ^ 2) (hv : v ≠ 0) :
    (2 * u) ^ 2 < 4 * p := by
  have : 0 < v ^ 2 := by positivity
  nlinarith

#print axioms curve_points_inert
#print axioms split_squares_step
