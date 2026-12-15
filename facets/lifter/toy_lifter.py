"""Toy model of a scaling theta lifter (2026-12-15, Jason Viera Sr.: "We make our own scaling theta lifter, it only
gets big when it needs to").  NOT theta lifts: a cost-accounting model of the chain, using the one structure the
expositions state (nasqret.github.io/riemann-rev guide): error ~ x/m (errors shared among m lifts) + cost(m) + sqrt(x)
(fixed). Fixed growth (dimension +(t+1) per lift) gives cost(m) ~ m, hence m ~ sqrt x and error ~ sqrt x.
Questions:
 A. If growth is adaptive and the cost grows like K m^b (b < 1), how many lifts are needed, and how much CRUDER (larger K)
    can each lift be while the total still reaches the sqrt x of RH?  (Crude lifts = simpler machinery = shorter proof.)
 B. "Only gets big when it needs to" in height: facets already work at all but a share s(T0) ~ 1.18/log T0 of heights
    (proved theorem); if heavy multiplicity is spent only there, what is the average saving?
Usage: python3 toy_lifter.py"""
import json, numpy as np
out = {}
print("A. Lifts needed and allowed crudeness K (error must stay <= 3 sqrt x; error = x/m + K m^b + sqrt x)")
print("   b = cost-growth exponent (1 = fixed growth as in the proof; smaller = adaptive)")
rows = []
for x in (1e6, 1e12, 1e24):
    for b in (1.0, 0.75, 0.5, 0.25, 0.0):
        # best m for given K: minimise x/m + K m^b ; need x/m <= sqrt x  ->  m >= sqrt x
        m = np.sqrt(x)                         # the multiplicity floor never moves
        Kmax = np.sqrt(x)/m**b                 # K m^b <= sqrt x
        rows.append(dict(x=x, b=b, lifts=m, Kmax=Kmax))
        print(f"   x = {x:.0e}, b = {b:4.2f}: lifts needed >= {m:.1e} (always sqrt x); each lift may be up to "
              f"{Kmax:.1e} times cruder than in the proof")
out['A'] = rows
print("B. Spending heavy multiplicity only at the heights where the simple facet can fail (share from the proved theorem)")
rowsB = []
for T0, s in ((1e3, .405), (4e3, .266), (4e6, .102), (1e12, .051), (1e40, .014)):
    rowsB.append(dict(T0=T0, share=s, saving=1/s))
    print(f"   T0 = {T0:.0e}: heavy work needed at {100*s:5.1f}% of heights -> average saving x{1/s:5.1f} (only ~ log T0)")
out['B'] = rowsB
print("Reading: adaptivity cannot lower the number of lifts (the multiplicity floor sqrt x comes from the shared-error\n"
      "term x/m), and it cannot beat the fixed sqrt x term. What it buys is SLACK: with cost growing like m^b, b < 1, each\n"
      "lift may be x^((1-b)/2) times cruder -- that is where a shorter proof could come from. Locality in height saves\n"
      "only a log factor, because the facet-failure share falls only like 1/log T0, and the hearing lemma still needs\n"
      "cheap multiplicity inside every facet window.")
json.dump(out, open('toy_lifter.json', 'w'), indent=1)
