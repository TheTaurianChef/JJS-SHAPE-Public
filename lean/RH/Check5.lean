import Mathlib

open Polynomial

def U : ℕ → ℤ
  | 0 => 0
  | 1 => 1
  | (n + 2) => 4 * U (n + 1) - 5 * U n

theorem inert_prime_divides (p : ℕ) [hp : Fact p.Prime] (h3 : p % 4 = 3) :
    (p : ℤ) ∣ U (p + 1) := by
  let f : (ZMod p)[X] := X ^ 2 + C 1
  have hdeg : f.degree ≠ 0 := by
    have : f.degree = 2 := by simp only [f]; compute_degree!
    rw [this]; exact two_ne_zero
  have : Nontrivial (AdjoinRoot f) := AdjoinRoot.nontrivial f hdeg
  have hinj : Function.Injective (algebraMap (ZMod p) (AdjoinRoot f)) :=
    (algebraMap (ZMod p) (AdjoinRoot f)).injective
  have : CharP (AdjoinRoot f) p := charP_of_injective_algebraMap hinj p
  set r : AdjoinRoot f := AdjoinRoot.root f with hr_def
  have h1 : r ^ 2 + 1 = 0 := by
    rw [hr_def]; simpa [f] using AdjoinRoot.eval₂_root f
  have hr : r ^ 2 = -1 := by linear_combination h1
  have key : ∀ n : ℕ, (2 + r) ^ n - (2 - r) ^ n = 2 * r * (U n : AdjoinRoot f) ∧
      (2 + r) ^ (n + 1) - (2 - r) ^ (n + 1) = 2 * r * (U (n + 1) : AdjoinRoot f) := by
    intro n
    induction n with
    | zero => exact ⟨by simp [U], by simp [U]; ring⟩
    | succ n ih =>
      refine ⟨ih.2, ?_⟩
      have hU : U (n + 2) = 4 * U (n + 1) - 5 * U n := rfl
      rw [show n + 1 + 1 = n + 2 by ring, hU]
      push_cast
      linear_combination 4 * ih.2 - 5 * ih.1 + ((2 + r) ^ n - (2 - r) ^ n) * hr
  obtain ⟨k, hk⟩ : ∃ k, p = 4 * k + 3 := ⟨p / 4, by omega⟩
  have hrp : r ^ p = -r := by
    have e : r ^ p = r ^ (2 * (2 * k + 1) + 1) := by congr 1; omega
    rw [e, pow_succ, pow_mul, hr, Odd.neg_one_pow ⟨k, rfl⟩]
    ring
  have h2p : (2 : AdjoinRoot f) ^ p = 2 := by
    have h := congrArg (algebraMap (ZMod p) (AdjoinRoot f)) (ZMod.pow_card (2 : ZMod p))
    rw [map_pow, map_ofNat] at h
    exact h
  have hα : (2 + r) ^ p = 2 - r := by rw [add_pow_char, h2p, hrp]; ring
  have hβ : (2 - r) ^ p = 2 + r := by rw [sub_pow_char, h2p, hrp]; ring
  set u : AdjoinRoot f := (U (p + 1) : AdjoinRoot f) with hu
  have h2u : 2 * u = 0 := by
    have hkey := (key (p + 1)).1
    linear_combination r * hkey - r * (2 + r) * hα + r * (2 - r) * hβ + 2 * u * hr
  have hz : (2 : ZMod p) * (U (p + 1) : ZMod p) = 0 := by
    apply hinj
    rw [map_mul, map_ofNat, map_intCast, map_zero]
    exact h2u
  have h2ne : (2 : ZMod p) ≠ 0 := by
    intro h
    have : ((2 : ℕ) : ZMod p) = 0 := by exact_mod_cast h
    rw [CharP.cast_eq_zero_iff (ZMod p) p] at this
    have := Nat.le_of_dvd (by norm_num) this
    omega
  have hU0 : (U (p + 1) : ZMod p) = 0 := (mul_eq_zero.mp hz).resolve_left h2ne
  exact (ZMod.intCast_zmod_eq_zero_iff_dvd _ _).mp hU0

#print axioms inert_prime_divides