import Mathlib

/-!
# The squeeze, with CM and Theorems A, B, C as placeholders

`L`      : the normalised covolume (log of the Gram determinant) of the lifted family
`hmain`  : the main term shared by all three theorems
`m`      : the number of theta lifts in the chain (about √x)
`rem`    : the prime sum at the top, less its expected value (the leftover)
`err`    : the total error from all three theorems

The placeholders are hypotheses, not axioms: nothing below assumes they are true.
-/

/-- The squeeze: if Theorems A and B give the upper bound and Theorem C the lower bound,
the main term cancels and only the leftover times the number of lifts remains. -/
theorem squeeze (L hmain m rem errAB errC : ℝ)
    (upperAB : L ≤ hmain - m * rem + errAB)   -- placeholder: Theorems A and B (short forms, enough forms)
    (lowerC  : hmain - errC ≤ L) :             -- placeholder: Theorem C (integral forms are long, via CM + product formula)
    m * rem ≤ errAB + errC := by
  linarith

/-- Dividing by the number of lifts: with m lifts, the leftover is at most (total error)/m.
With m ≈ √x this is the saving of x^(−1/2), the ½ of the critical line. -/
theorem leftover_bound (L hmain m rem errAB errC : ℝ) (hm : 0 < m)
    (upperAB : L ≤ hmain - m * rem + errAB) (lowerC : hmain - errC ≤ L) :
    rem ≤ (errAB + errC) / m := by
  rw [le_div_iff₀ hm]
  linarith [squeeze L hmain m rem errAB errC upperAB lowerC]

/-- The ½ made explicit: if the chain has at least √x lifts and the total error is at most E,
the leftover is at most E / √x. -/
theorem half_from_counting (x E rem : ℝ) (hx : 0 < x) (m : ℝ) (hm : Real.sqrt x ≤ m)
    (hE : 0 ≤ E) (hrem : rem ≤ E / m) : rem ≤ E / Real.sqrt x := by
  have hs : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx
  exact hrem.trans (div_le_div_of_nonneg_left hE hs hm)

#print axioms squeeze
#print axioms leftover_bound
#print axioms half_from_counting
