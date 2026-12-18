import itertools, numpy as np, time
exec(open("lemmaE_push.py").read().split("st = {")[0]); exec(open("cert_bb.py").read())
U = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 1, 2), (1, 2, 0), (1, 2, 1), (1, 2, 2)]
target = 2.0573   # LB(T) = 2.05730... (value of an explicit P on T); prove Hc(U) < 2.0573
t0 = time.time(); ok, n, info = prove_below(U, (2, 3, 3), [0.5] * 3, target)
print("PROVED Hc(U) < %.4f" % target if ok else "not proved", "| boxes:", n, "| worst box bound:", info if ok else info[:1], "|", round(time.time() - t0), "s")
