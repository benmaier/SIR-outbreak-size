import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from paper_style import use_paper_style
use_paper_style()
import matplotlib.pyplot as pl
from scipy.optimize import brentq
from paper_style import COLORS as colors

def exact(R):
    return 1-np.exp(-brentq(lambda u: u-R*(1-np.exp(-u)), 1e-9, R+1))

def omega_p(p, R):
    if p == 0:
        return 1-1/R**2
    b = 2*R**(-p)-1
    return np.where(b > 0, 1-np.abs(b)**(1/p), 1.)

with open('./result_data/outbreak_size_for_countries.json', 'r') as f:
    countries = json.load(f)

fig, ax = pl.subplots(2, 4, figsize=(11, 3.5), sharex=True, sharey=True)
ax = ax.flatten()
for i, country in enumerate(countries):
    R = np.array(country['R0'])
    Om = np.array(country['Omega'])
    curves = [
        ('SIR exact', np.array([exact(r) for r in R]), colors[5], '-', 2.5, 0.5),
        (r'Ω$^{(p)}$, p $\rightarrow$ 0, 1-1/R$_0^2$', omega_p(0, R), colors[0], '-', 1.3, 1),
        (r'Ω$^{(p)}$, p = 0.2', omega_p(0.2, R), colors[4], '-', 1.3, 1),
        (r'Ω$^{(p)}$, p = 1/3', omega_p(1/3, R), colors[1], '-', 1.3, 1),
        (r'1-($\sqrt{1+8/\mathrm{R}_0^3}$-1)/2', 1-(np.sqrt(1+8/R**3)-1)/2, colors[2], '-.', 1.3, 1),
        (r'1-($\sqrt{3+6/\mathrm{R}_0}$-2)$^2$', np.where(R < 6, 1-(np.sqrt(3+6/np.minimum(R, 6))-2)**2, np.nan), colors[3], '--', 1.3, 1),
    ]
    for label, y, c, ls, lw, alpha in curves:
        ax[i].plot(R, np.abs(1-y/Om), ls, color=c, lw=lw, alpha=alpha, label=label)
    ax[i].set_yscale('log')
    ax[i].set_title(country['country'], fontsize='small')
    ax[i].set_ylim(1e-3, 1)
    ax[i].set_xlim(1, 10)
    ax[i].set_xticks([1, 2, 4, 6, 8, 10])
    ax[i].grid()

for a in ax[4:]:
    a.set_xlabel('basic reproduction number R$_0$')
ax[0].set_ylabel('relative error')
ax[4].set_ylabel('relative error')
fig.tight_layout(rect=[0, 0, 1, 0.9])
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=6, fontsize='small', handlelength=2)
out = sys.argv[1] if len(sys.argv) > 1 else './figures/SEAIR_country_errors_bounds.pdf'
fig.savefig(out)
