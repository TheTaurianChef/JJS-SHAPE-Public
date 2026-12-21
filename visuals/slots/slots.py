import numpy as np, json
from scipy.special import loggamma
Z = np.load('../../data/zeros1500.npy')
def Ns(t): return (np.imag(loggamma(0.25 + 0.5j*t)) - 0.5*t*np.log(np.pi))/np.pi + 1
t = np.linspace(14.0, Z[-1] - 1, 400001); dt = t[1] - t[0]
N = np.searchsorted(Z, t, side='right'); S = N - Ns(t)
cumS = np.cumsum(S)*dt; mean = cumS/(t - t[0])
d = (np.arange(1, len(Z) + 1) - 0.5) - Ns(Z)
print('slot offsets: RMS %.3f, max |d| %.3f, share outside own slot (|d| > 1/2) %.1f%%' % (np.sqrt(np.mean(d**2)), np.abs(d).max(), 100*np.mean(np.abs(d) > .5)))
print('integral of S from 14 to T: max |.| = %.3f; final %.3f; mean S over [14, %.0f] = %.4f' % (np.abs(cumS).max(), cumS[-1], t[-1], mean[-1]))
W = 50.0; k = int(W/dt); wm = np.convolve(S, np.ones(k)/k, mode='valid')
print('mean of S over windows of length 50: min %.3f max %.3f (std %.3f)' % (wm.min(), wm.max(), wm.std()))
# pretend the pair of zeros nearest 500 is off the line: the on-line count loses 2 from there on
g = Z[np.argmin(abs(Z - 500))]; S0 = S - 2*(t > g)
cumS0 = np.cumsum(S0)*dt; mean0 = cumS0/(t - t[0]); wm0 = np.convolve(S0, np.ones(k)/k, mode='valid')
print('with an off-line pair at %.2f: window means after it: min %.3f max %.3f; integral at the end %.1f' % (g, wm0[t[:len(wm0)] > g].min(), wm0[t[:len(wm0)] > g].max(), cumS0[-1]))
# how far above g until the integral clearly leaves anything S itself ever does
lim = np.abs(cumS).max(); idx = np.nonzero((t > g) & (np.abs(cumS0) > 2*lim))[0]
print('the echo exceeds twice the largest |integral of S| by height %.1f (%.1f above the pair)' % (t[idx[0]], t[idx[0]] - g))
sel = slice(0, len(t), 400)
json.dump(dict(t=t[sel].tolist(), S=S[sel].tolist(), cumS=cumS[sel].tolist(), cumS0=cumS0[sel].tolist(), g=float(g),
               wt=t[:len(wm)][::400].tolist(), wm=wm[::400].tolist(), wm0=wm0[::400].tolist(), d=d.tolist()), open('slots.json', 'w'))
