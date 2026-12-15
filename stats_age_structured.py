"""Print the numbers quoted in the paper for the comparison with the
age-structured model. Values at R0 = 2, 2.5, 3 and 5 are linearly interpolated
on the grid of 60 values of R0. Reductions exclude the trivial point Re = R0."""
import json
import numpy as np
from scipy.optimize import brentq

def exact(R):
    return 1-np.exp(-brentq(lambda u: u-R*(1-np.exp(-u)), 1e-9, R+1))

def omega4(R):
    A = np.sqrt(3+81/R**2)-9/R
    return 1-3**(1/3)/27*((A**(2/3)-3**(1/3))/A**(1/3))**4

heur_reduction = lambda R0, Re: (R0**2-Re**2)/(Re**2*(R0**2-1))

countries = json.load(open('./result_data/outbreak_size_for_countries.json'))
names = [c['country'] for c in countries]

print('relative deviation from the age-structured model, median over countries (range)')
for R0 in (2, 3):
    o2 = np.array([(1-1/R0**2)/np.interp(R0, c['R0'], c['Omega'])-1 for c in countries])
    ex = np.array([exact(R0)/np.interp(R0, c['R0'], c['Omega'])-1 for c in countries])
    print(f'  R0 = {R0}: Omega_2 {np.median(o2):+.3f} ({o2.min():+.3f} to {o2.max():+.3f}, largest: {names[np.argmax(o2)]}),'
          f' exact homogeneous {np.median(ex):+.3f} ({ex.min():+.3f} to {ex.max():+.3f})')

print('change of sign of the error of Omega_2, and best heuristic by range')
for c in countries:
    R = np.array(c['R0']); Om = np.array(c['Omega'])
    o2 = (1-1/R**2)/Om-1
    k = np.argmax(o2 < 0)
    cross = R[k-1]+(R[k]-R[k-1])*o2[k-1]/(o2[k-1]-o2[k])
    H = {'KM': 2*(1-1/R)/R, 'Omega_1': 1-1/(2*R-1), 'Omega_2': 1-1/R**2, 'Omega_4': omega4(R),
         'exact': np.array([exact(r) for r in R])}
    keys = list(H)
    best = [keys[np.argmin([abs(H[key][i]/Om[i]-1) for key in keys])] for i in range(len(R))]
    seg, s = [], 0
    for i in range(1, len(R)+1):
        if i == len(R) or best[i] != best[s]:
            seg.append(f'{best[s]} {R[s]:.2f}-{R[i-1]:.2f}'); s = i
    print(f"  {c['country']:16s} sign change at R0 = {cross:.2f}; " + ', '.join(seg))

print('reduction in outbreak size: deviation of the heuristic from the age-structured model (percentage points)')
dev_all = []
for n in (7, 14, 24, 40, 50):
    dh, de = [], []
    for c in countries:
        R = np.array(c['R0']); Om = np.array(c['Omega'])
        act = 1-Om[:n]/Om[n]
        dh += list(heur_reduction(R[n], R[:n])-act)
        de += list(1-np.array([exact(r) for r in R[:n]])/exact(R[n])-act)
    dh, de = np.array(dh), np.array(de); dev_all += list(dh)
    print(f'  R0 = {R[n]:.1f}: median |dev| heuristic {100*np.median(abs(dh)):.2f}, exact homogeneous {100*np.median(abs(de)):.2f}')
dev_all = np.array(dev_all)
print(f'  all: median {100*np.median(abs(dev_all)):.2f}, within 5 points {100*np.mean(abs(dev_all) < 0.05):.1f}%, '
      f'maximum {100*abs(dev_all).max():.1f}, heuristic below actual in {np.mean(dev_all < 0)*100:.0f}% of cases')
print(f'  largest overestimate of the actual reduction by the heuristic: {100*dev_all.max():.1f} percentage points')
half = [1-np.interp(2.5, c['R0'], c['Omega'])/np.interp(5, c['R0'], c['Omega']) for c in countries]
print(f'  halving contacts at R0 = 5: actual {100*min(half):.1f}% to {100*max(half):.1f}%, heuristic {100*heur_reduction(5, 2.5):.1f}%, exact homogeneous {100*(1-exact(2.5)/exact(5)):.1f}%')

print('homogeneous model: heuristic minus exact reduction (percentage points) over 1 < Re < R0')
for R0 in (2, 2.3, 3, 5):
    Re = np.linspace(1.001, R0-1e-3, 2000)
    dev = heur_reduction(R0, Re)-(1-np.array([exact(r) for r in Re])/exact(R0))
    print(f'  R0 = {R0}: {100*dev.min():+.2f} to {100*dev.max():+.2f}')
