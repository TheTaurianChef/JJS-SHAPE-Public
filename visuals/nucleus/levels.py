# Measured neutron resonances (ENDF/B-VIII.0 evaluation, via OpenMC HDF5, 0 K elastic cross section).
# s-wave resonances interfere with potential scattering: the cross section dips below the smooth
# background just below the resonance. p-wave ones (at these energies) do not. Use that to pick s-wave.
import h5py, numpy as np, json, sys
from scipy.signal import find_peaks
SRC = "/home/claude/openmc-data-storage/endf-b-viii.0-nndc/h5_files/neutron/"
def swave(n, emax):
    g = h5py.File(SRC + n + ".h5")[n]; E = g['energy/0K'][()]; s = g['reactions/reaction_002/0K/xs'][()]
    m = (E > 1) & (E < emax); E, s = E[m], s[m]
    pk, _ = find_peaks(np.log(s), prominence=0.3)
    bg = np.median(s)  # potential scattering level
    out = []
    for i, p in enumerate(pk):
        lo = pk[i-1] if i else 0
        dip = s[lo:p].min()
        out.append((E[p], s[p], dip / bg))
    return np.array(out), bg
if __name__ == "__main__":
    for n, emax in [("Th232", 4000), ("Er166", 6000)]:
        o, bg = swave(n, emax)
        sw = o[o[:, 2] < 0.5]
        print(n, "bg %.1f b" % bg, "peaks", len(o), "with dip", len(sw), "mean gap %.1f eV" % np.mean(np.diff(sw[:, 0])))
        print("  dip ratio hist", np.histogram(o[:, 2], bins=[0, .1, .3, .5, .7, .9, 1.1, 10])[0])
