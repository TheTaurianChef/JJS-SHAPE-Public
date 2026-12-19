from mpmath import mp, zetazero
import json, sys
mp.dps = 20; N = int(sys.argv[1])
z = [float(zetazero(n).imag) for n in range(1, N + 1)]
json.dump(z, open(f"zeros{N}.json", "w"))
