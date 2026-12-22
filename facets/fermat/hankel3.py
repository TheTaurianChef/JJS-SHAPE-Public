import mpmath as mp
exec(open('hankel2.py').read().split("res = {}")[0])
for sigma, N in ((1.0, 15), (1.5, 25)):
    m = moments(pts_for(0), 2*N - 1, sigma); H = mp.matrix([[m[i + j] for j in range(N)] for i in range(N)])
    ev = mp.eigsy(H)[0]; lo, hi = min(ev), max(ev)
    m2 = moments(pts_for('0.05'), 2*N - 1, sigma); H2 = mp.matrix([[m2[i + j] for j in range(N)] for i in range(N)])
    ev2 = mp.eigsy(H2)[0]
    print(f"sigma {sigma} N {N}: true zeros smallest/largest eigenvalue {mp.nstr(lo/hi, 3)} | planted delta 0.05: smallest {mp.nstr(min(ev2)/max(ev2), 3)} | digits needed ~ {int(-mp.log10(abs(min(ev2))/max(ev2))) + 1}")
