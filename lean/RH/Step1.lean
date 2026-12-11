import Mathlib

theorem binding_not_too_big (n : ℕ) : Nat.choose (2 * n) n ≤ 4 ^ n := (Nat.choose_le_two_pow _ _).trans (le_of_eq (by rw [pow_mul]; norm_num))

theorem primes_fit_in_binding (p n : ℕ) (hp : p.Prime) (h1 : n < p) (h2 : p ≤ 2 * n) : p ∣ Nat.choose (2 * n) n := by simpa [two_mul] using hp.dvd_choose_add h1 h1 (by omega)

theorem primes_in_window_dvd_binding (n : ℕ) : (∏ p ∈ (Finset.Ioc n (2 * n)).filter Nat.Prime, p) ∣ Nat.choose (2 * n) n := Finset.prod_primes_dvd _ (fun _ ha => (Finset.mem_filter.mp ha).2.prime) (fun a ha => primes_fit_in_binding a n (Finset.mem_filter.mp ha).2 (Finset.mem_Ioc.mp (Finset.mem_filter.mp ha).1).1 (Finset.mem_Ioc.mp (Finset.mem_filter.mp ha).1).2)

theorem primes_in_window_le (n : ℕ) : ∏ p ∈ (Finset.Ioc n (2 * n)).filter Nat.Prime, p ≤ 4 ^ n := (Nat.le_of_dvd (Nat.choose_pos (by omega)) (primes_in_window_dvd_binding n)).trans (binding_not_too_big n)

example : 11 * 13 * 17 * 19 = 46189 ∧ 46189 ≤ 4 ^ 10 := by norm_num

#print axioms primes_in_window_le
