import Mathlib

def U : ℕ → ℤ
  | 0 => 0
  | 1 => 1
  | (n + 2) => 4 * U (n + 1) - 5 * U n

theorem split_prime_divides (p : ℕ) [hp : Fact p.Prime] (h1 : p % 4 = 1) (h5 : p ≠ 5) :
    (p : ℤ) ∣ U (p - 1) := by
  obtain ⟨s, hs⟩ := ZMod.exists_sq_eq_neg_one_iff.mpr (by omega : p % 4 ≠ 3)
  have hr : s ^ 2 = -1 := by linear_combination -hs
  have key : ∀ n : ℕ, (2 + s) ^ n - (2 - s) ^ n = 2 * s * (U n : ZMod p) ∧
      (2 + s) ^ (n + 1) - (2 - s) ^ (n + 1) = 2 * s * (U (n + 1) : ZMod p) := by
    intro n
    induction n with
    | zero => exact ⟨by simp [U], by simp [U]; ring⟩
    | succ n ih =>
      refine ⟨ih.2, ?_⟩
      have hU : U (n + 2) = 4 * U (n + 1) - 5 * U n := rfl
      rw [show n + 1 + 1 = n + 2 by ring, hU]
      push_cast
      linear_combination 4 * ih.2 - 5 * ih.1 + ((2 + s) ^ n - (2 - s) ^ n) * hr
  have h5ne : (5 : ZMod p) ≠ 0 := by
    intro h
    have h' : ((5 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
    rw [CharP.cast_eq_zero_iff (ZMod p) p] at h'
    exact h5 ((Nat.prime_dvd_prime_iff_eq hp.out Nat.prime_five).mp h')
  have hα0 : (2 + s : ZMod p) ≠ 0 := by
    intro h; apply h5ne; linear_combination (2 - s) * h - hs
  have hβ0 : (2 - s : ZMod p) ≠ 0 := by
    intro h; apply h5ne; linear_combination (2 + s) * h - hs
  have hα : (2 + s) ^ (p - 1) = 1 := ZMod.pow_card_sub_one_eq_one hα0
  have hβ : (2 - s) ^ (p - 1) = 1 := ZMod.pow_card_sub_one_eq_one hβ0
  have h2su : 2 * s * (U (p - 1) : ZMod p) = 0 := by
    rw [← (key (p - 1)).1, hα, hβ, sub_self]
  have hs0 : s ≠ 0 := by
    intro h; rw [h] at hs; norm_num at hs
  have h2ne : (2 : ZMod p) ≠ 0 := by
    intro h
    have h' : ((2 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
    rw [CharP.cast_eq_zero_iff (ZMod p) p] at h'
    have := Nat.le_of_dvd (by norm_num) h'
    have := hp.out.two_le
    omega
  have hU0 : (U (p - 1) : ZMod p) = 0 :=
    (mul_eq_zero.mp h2su).resolve_left (mul_ne_zero h2ne hs0)
  exact (ZMod.intCast_zmod_eq_zero_iff_dvd _ _).mp hU0

#print axioms split_prime_divides