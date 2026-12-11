import Mathlib

def V : ℕ → ℤ
  | 0 => 0
  | 1 => 1
  | (n + 2) => 5 * V (n + 1) - 7 * V n

theorem triangular_split_prime_divides (p : ℕ) [hp : Fact p.Prime] (h1 : p % 3 = 1) (h7 : p ≠ 7) :
    (p : ℤ) ∣ V (p - 1) := by
  -- the halves already exist mod p: a cube root of unity ω ≠ 1
  have : Fact (Nat.Prime 3) := ⟨Nat.prime_three⟩
  have h3dvd : 3 ∣ Fintype.card (ZMod p)ˣ := by
    rw [ZMod.card_units]; omega
  obtain ⟨g, hg⟩ := exists_prime_orderOf_dvd_card 3 h3dvd
  set w : ZMod p := (g : ZMod p) with hw_def
  have hw3 : w ^ 3 = 1 := by
    have := pow_orderOf_eq_one g
    rw [hg] at this
    rw [hw_def, ← Units.val_pow_eq_pow_val, this, Units.val_one]
  have hw1 : w ≠ 1 := by
    intro h
    have : g = 1 := Units.ext (by rw [← hw_def, h, Units.val_one])
    rw [this, orderOf_one] at hg
    norm_num at hg
  have hw : w ^ 2 + w + 1 = 0 := by
    have hm : (w - 1) * (w ^ 2 + w + 1) = 0 := by linear_combination hw3
    exact (mul_eq_zero.mp hm).resolve_left (sub_ne_zero.mpr hw1)
  -- key identity: (3 + ω)ⁿ − (2 − ω)ⁿ = (1 + 2ω)·Vₙ
  have key : ∀ n : ℕ, (3 + w) ^ n - (2 - w) ^ n = (1 + 2 * w) * (V n : ZMod p) ∧
      (3 + w) ^ (n + 1) - (2 - w) ^ (n + 1) = (1 + 2 * w) * (V (n + 1) : ZMod p) := by
    intro n
    induction n with
    | zero => exact ⟨by simp [V], by simp [V]; ring⟩
    | succ n ih =>
      refine ⟨ih.2, ?_⟩
      have hV : V (n + 2) = 5 * V (n + 1) - 7 * V n := rfl
      rw [show n + 1 + 1 = n + 2 by ring, hV]
      push_cast
      linear_combination 5 * ih.2 - 7 * ih.1 + ((3 + w) ^ n - (2 - w) ^ n) * hw
  -- both halves are nonzero: their product is the norm 7, and p ≠ 7
  have h7ne : (7 : ZMod p) ≠ 0 := by
    intro h
    have h' : ((7 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
    rw [CharP.cast_eq_zero_iff (ZMod p) p] at h'
    exact h7 ((Nat.prime_dvd_prime_iff_eq hp.out (by norm_num)).mp h')
  have hα0 : (3 + w : ZMod p) ≠ 0 := by
    intro h; apply h7ne; linear_combination (2 - w) * h + hw
  have hβ0 : (2 - w : ZMod p) ≠ 0 := by
    intro h; apply h7ne; linear_combination (3 + w) * h + hw
  -- Fermat: each half returns to 1 after p − 1 steps
  have hα : (3 + w) ^ (p - 1) = 1 := ZMod.pow_card_sub_one_eq_one hα0
  have hβ : (2 - w) ^ (p - 1) = 1 := ZMod.pow_card_sub_one_eq_one hβ0
  have hz : (1 + 2 * w) * (V (p - 1) : ZMod p) = 0 := by
    rw [← (key (p - 1)).1, hα, hβ, sub_self]
  -- (1 + 2ω)² = −3, nonzero since p ≠ 3
  have h3ne : (3 : ZMod p) ≠ 0 := by
    intro h
    have h' : ((3 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
    rw [CharP.cast_eq_zero_iff (ZMod p) p] at h'
    have := (Nat.prime_dvd_prime_iff_eq hp.out Nat.prime_three).mp h'
    omega
  have hc : (1 + 2 * w : ZMod p) ≠ 0 := by
    intro h; apply h3ne; linear_combination (-(1 + 2 * w)) * h + 4 * hw
  have hV0 : (V (p - 1) : ZMod p) = 0 := (mul_eq_zero.mp hz).resolve_left hc
  exact (ZMod.intCast_zmod_eq_zero_iff_dvd _ _).mp hV0

#print axioms triangular_split_prime_divides
