import Mathlib

open Finset

theorem binding_not_too_big (n : ℕ) : Nat.choose (2 * n) n ≤ 4 ^ n := (Nat.choose_le_two_pow _ _).trans (le_of_eq (by rw [pow_mul]; norm_num))

theorem primes_fit_in_binding (p n : ℕ) (hp : p.Prime) (h1 : n < p) (h2 : p ≤ 2 * n) : p ∣ Nat.choose (2 * n) n := by simpa [two_mul] using hp.dvd_choose_add h1 h1 (by omega)

theorem primes_in_window_dvd_binding (n : ℕ) : (∏ p ∈ (Ioc n (2 * n)).filter Nat.Prime, p) ∣ Nat.choose (2 * n) n := prod_primes_dvd _ (fun _ ha => (mem_filter.mp ha).2.prime) (fun a ha => primes_fit_in_binding a n (mem_filter.mp ha).2 (mem_Ioc.mp (mem_filter.mp ha).1).1 (mem_Ioc.mp (mem_filter.mp ha).1).2)

theorem primes_in_window_le (n : ℕ) : ∏ p ∈ (Ioc n (2 * n)).filter Nat.Prime, p ≤ 4 ^ n := (Nat.le_of_dvd (Nat.choose_pos (by omega)) (primes_in_window_dvd_binding n)).trans (binding_not_too_big n)

/-- The halving chain: walking down from 2^k by halving, each window (m, 2m] costs at most 4^m,
so the product of every prime up to 2^k is at most 4^(2^k). -/
theorem halving_chain (k : ℕ) : ∏ p ∈ (Ioc 0 (2 ^ k)).filter Nat.Prime, p ≤ 4 ^ (2 ^ k) := by
  induction k with
  | zero => decide
  | succ k ih =>
    have hsplit : Ioc 0 (2 ^ (k + 1)) = Ioc 0 (2 ^ k) ∪ Ioc (2 ^ k) (2 * 2 ^ k) := by
      rw [Ioc_union_Ioc_eq_Ioc (by positivity) (by omega), pow_succ, mul_comm]
    have hdisj : Disjoint (Ioc 0 (2 ^ k)) (Ioc (2 ^ k) (2 * 2 ^ k)) :=
      Ioc_disjoint_Ioc_of_le le_rfl
    rw [hsplit, filter_union, prod_union (disjoint_filter_filter hdisj)]
    calc (∏ p ∈ (Ioc 0 (2 ^ k)).filter Nat.Prime, p) *
          ∏ p ∈ (Ioc (2 ^ k) (2 * 2 ^ k)).filter Nat.Prime, p
        ≤ 4 ^ (2 ^ k) * 4 ^ (2 ^ k) := Nat.mul_le_mul ih (primes_in_window_le _)
      _ = 4 ^ (2 ^ (k + 1)) := by rw [← pow_add, pow_succ]; ring_nf

example : (∏ p ∈ (Ioc 0 (2 ^ 5)).filter Nat.Prime, p) = 200560490130 := by decide

#print axioms halving_chain
