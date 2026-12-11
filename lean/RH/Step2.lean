import Mathlib

open Polynomial

def V : ℕ → ℤ
  | 0 => 0
  | 1 => 1
  | (n + 2) => 5 * V (n + 1) - 7 * V n

theorem triangular_inert_prime_divides (p : ℕ) [hp : Fact p.Prime] (h3 : p % 3 = 2) :
    (p : ℤ) ∣ V (p + 1) := by
  let f : (ZMod p)[X] := X ^ 2 + X + C 1
  have hdeg : f.degree ≠ 0 := by
    have : f.degree = 2 := by simp only [f]; compute_degree!
    rw [this]; exact two_ne_zero
  have : Nontrivial (AdjoinRoot f) := AdjoinRoot.nontrivial f hdeg
  have hinj : Function.Injective (algebraMap (ZMod p) (AdjoinRoot f)) :=
    (algebraMap (ZMod p) (AdjoinRoot f)).injective
  have : CharP (AdjoinRoot f) p := charP_of_injective_algebraMap hinj p
  set w : AdjoinRoot f := AdjoinRoot.root f with hw_def
  have hw : w ^ 2 + w + 1 = 0 := by
    rw [hw_def]; simpa [f] using AdjoinRoot.eval₂_root f
  have hw3 : w ^ 3 = 1 := by linear_combination (w - 1) * hw
  -- the two halves: α = 3 + ω, β = 3 + ω² = 2 - ω
  have key : ∀ n : ℕ, (3 + w) ^ n - (2 - w) ^ n = (1 + 2 * w) * (V n : AdjoinRoot f) ∧
      (3 + w) ^ (n + 1) - (2 - w) ^ (n + 1) = (1 + 2 * w) * (V (n + 1) : AdjoinRoot f) := by
    intro n
    induction n with
    | zero => exact ⟨by simp [V], by simp [V]; ring⟩
    | succ n ih =>
      refine ⟨ih.2, ?_⟩
      have hV : V (n + 2) = 5 * V (n + 1) - 7 * V n := rfl
      rw [show n + 1 + 1 = n + 2 by ring, hV]
      push_cast
      linear_combination 5 * ih.2 - 7 * ih.1 + ((3 + w) ^ n - (2 - w) ^ n) * hw
  obtain ⟨k, hk⟩ : ∃ k, p = 3 * k + 2 := ⟨p / 3, by omega⟩
  -- the mirror: for p ≡ 2 (mod 3), the p-th power sends ω to ω²
  have hwp : w ^ p = -1 - w := by
    have e : w ^ p = (w ^ 3) ^ k * w ^ 2 := by
      rw [← pow_mul, ← pow_add]; congr 1
    rw [e, hw3, one_pow, one_mul]
    linear_combination hw
  have h3p : (3 : AdjoinRoot f) ^ p = 3 := by
    have h := congrArg (algebraMap (ZMod p) (AdjoinRoot f)) (ZMod.pow_card (3 : ZMod p))
    rw [map_pow, map_ofNat] at h
    exact h
  have h2p : (2 : AdjoinRoot f) ^ p = 2 := by
    have h := congrArg (algebraMap (ZMod p) (AdjoinRoot f)) (ZMod.pow_card (2 : ZMod p))
    rw [map_pow, map_ofNat] at h
    exact h
  have hα : (3 + w) ^ p = 2 - w := by rw [add_pow_char, h3p, hwp]; ring
  have hβ : (2 - w) ^ p = 3 + w := by rw [sub_pow_char, h2p, hwp]; ring
  -- both halves return to the norm 7 at step p + 1, so (1 + 2ω)·V = 0; squaring 1 + 2ω gives −3
  have h3u : 3 * (V (p + 1) : AdjoinRoot f) = 0 := by
    have hkey := (key (p + 1)).1
    rw [pow_succ, pow_succ, hα, hβ] at hkey
    linear_combination (1 + 2 * w) * hkey + 4 * (V (p + 1) : AdjoinRoot f) * hw
  have hz : (3 : ZMod p) * (V (p + 1) : ZMod p) = 0 := by
    apply hinj
    rw [map_mul, map_ofNat, map_intCast, map_zero]
    exact h3u
  have h3ne : (3 : ZMod p) ≠ 0 := by
    intro h
    have : ((3 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
    rw [CharP.cast_eq_zero_iff (ZMod p) p] at this
    have := (Nat.prime_dvd_prime_iff_eq hp.out Nat.prime_three).mp this
    omega
  have hV0 : (V (p + 1) : ZMod p) = 0 := (mul_eq_zero.mp hz).resolve_left h3ne
  exact (ZMod.intCast_zmod_eq_zero_iff_dvd _ _).mp hV0

#print axioms triangular_inert_prime_divides
