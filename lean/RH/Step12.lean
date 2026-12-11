import Mathlib

/-- The symmetric power lift's coefficients at a prime p with Hecke value a:
S₀ = 1, S₁ = a, Sₖ₊₂ = a·Sₖ₊₁ − p·Sₖ. -/
def S (a p : ℤ) : ℕ → ℤ
  | 0 => 1
  | 1 => a
  | (k + 2) => a * S a p (k + 1) - p * S a p k

/-- Inert primes (a = 0): odd levels vanish exactly, and level 2j is exactly (−p)^j,
so each lift gains exactly a factor of p every two levels: the exact rate k/2. -/
theorem lift_inert (p : ℤ) (j : ℕ) : S 0 p (2 * j) = (-p) ^ j ∧ S 0 p (2 * j + 1) = 0 := by
  induction j with
  | zero => exact ⟨by simp [S], by simp [S]⟩
  | succ j ih =>
    have h1 : S 0 p (2 * (j + 1)) = 0 * S 0 p (2 * j + 1) - p * S 0 p (2 * j) := by
      rw [show 2 * (j + 1) = 2 * j + 2 by ring]; rfl
    have h2 : S 0 p (2 * (j + 1) + 1) = 0 * S 0 p (2 * (j + 1)) - p * S 0 p (2 * j + 1) := by
      rw [show 2 * (j + 1) + 1 = (2 * j + 1) + 2 by ring]; rfl
    refine ⟨?_, ?_⟩
    · rw [h1, ih.1, pow_succ]; ring
    · rw [h2, ih.2]; ring

/-- Split primes (p ∤ a): every level is ≡ a^k mod p, so p never divides any lift. -/
theorem lift_split (a p : ℤ) (hp : Prime p) (ha : ¬ p ∣ a) (k : ℕ) : ¬ p ∣ S a p k := by
  have key : ∀ k : ℕ, S a p k ≡ a ^ k [ZMOD p] ∧ S a p (k + 1) ≡ a ^ (k + 1) [ZMOD p] := by
    intro k
    induction k with
    | zero => exact ⟨by simp [S], by simp [S]⟩
    | succ k ih =>
      refine ⟨ih.2, ?_⟩
      have hS : S a p (k + 1 + 1) = a * S a p (k + 1) - p * S a p k := rfl
      rw [hS]
      have hp0 : p * S a p k ≡ 0 [ZMOD p] := Int.modEq_zero_iff_dvd.mpr (dvd_mul_right p _)
      calc a * S a p (k + 1) - p * S a p k ≡ a * a ^ (k + 1) - 0 [ZMOD p] :=
            Int.ModEq.sub (Int.ModEq.mul_left _ ih.2) hp0
        _ = a ^ (k + 1 + 1) := by ring
  intro hd
  have h0 : a ^ k ≡ 0 [ZMOD p] := ((key k).1.symm.trans (Int.modEq_zero_iff_dvd.mpr hd))
  exact ha (hp.dvd_of_dvd_pow (Int.modEq_zero_iff_dvd.mp h0))

#print axioms lift_inert
#print axioms lift_split
