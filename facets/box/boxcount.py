import mpmath as mp
exec(open('boxs.py').read().split("# zeros:")[0])
mp.mp.dps = 30
def count(b0, b1, t0, t1, n=24000):
    pts = [mp.mpc(b0 + (b1-b0)*j/n, t0) for j in range(n)] + [mp.mpc(b1, t0 + (t1-t0)*j/n) for j in range(n)] + \
          [mp.mpc(b1 - (b1-b0)*j/n, t1) for j in range(n)] + [mp.mpc(b0, t1 - (t1-t0)*j/n) for j in range(n)]
    pts.append(pts[0]); tot = 0; prev = D(pts[0])
    for q in pts[1:]:
        cur = D(q); tot += mp.im(mp.log(cur/prev)); prev = cur
    return float(tot/(2*mp.pi))
print("zeros with 0.1 < height < 60: in -0.5 < Re s < 1.5:", round(count(-0.5, 1.5, 0.1, 60), 3),
      "| in 0.49 < Re s < 0.51:", round(count(0.49, 0.51, 0.1, 60), 3), "| in 0.3 < Re s < 0.7:", round(count(0.3, 0.7, 0.1, 60), 3))
