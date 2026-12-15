import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from paper_style import use_paper_style
use_paper_style()
import matplotlib.pyplot as pl
from matplotlib.ticker import PercentFormatter
from scipy.optimize import brentq
from paper_style import COLORS as colors

exact = lambda R: 1-brentq(lambda s: R*(1-s)+np.log(s), 1e-300, 1-1e-13)
R = np.logspace(np.log10(1.001), np.log10(40), 3000)
E = np.array([exact(r) for r in R])
Rm = np.logspace(np.log10(1.03), np.log10(40), 50)
Em = np.array([exact(r) for r in Rm])

def omega_p(p, R):
    if p == 0:
        return 1-1/R**2
    b = 2*R**(-p)-1
    return np.where(b > 0, 1-np.abs(b)**(1/p), 1.)

curves = [
    (r'Ω$^{(p)}$, p = 1/3',  omega_p(1/3, R), colors[1], '-'),
    (r'Ω$^{(p)}$, p = 0.2',  omega_p(0.2, R), colors[4], '-'),
    (r'Ω$^{(p)}$, p $\rightarrow$ 0, 1-1/R$_0^2$', omega_p(0, R), colors[0], '-'),
    (r'1-($\sqrt{1+8/\mathrm{R}_0^3}$-1)/2', 1-(np.sqrt(1+8/R**3)-1)/2, colors[2], '-.'),
    (r'1-($\sqrt{3+6/\mathrm{R}_0}$-2)$^2$', np.where(R < 6, 1-(np.sqrt(3+6/R)-2)**2, np.nan), colors[3], '--'),
]

PANELS = ('c', 'd')
fig, (a, b) = pl.subplots(1, 2, figsize=(8, 3.5))
ia = a.inset_axes([0.36, 0.13, 0.62, 0.56])
Rmain = np.concatenate([np.arange(1.05, 2, 0.1), np.arange(2, 6.01, 0.25)])
handles = a.plot(Rmain, [exact(r) for r in Rmain], lw=1.5, c='#333333', ls='none', marker='.', ms=7, mfc='w', mec='k', label='SIR-type models, exact', zorder=5)
ia.plot(Rm, 1-Em, lw=1.5, c='#333333', ls='none', marker='.', ms=5, mfc='w', mec='k', zorder=5)
for label, y, c, ls in curves:
    handles += a.plot(R, y, ls, color=c, lw=1.3, label=label)
    ia.plot(R, np.where(1-y > 0, 1-y, np.nan), ls, color=c, lw=1.3)
    b.plot(R, (y-E)/E, ls, color=c, lw=1.3)
b.plot([1, 10], [0, 0], ':', lw=1, c='k')

a.set_xlim(1, 6)
a.set_ylim(0, 1.03)
a.set_xlabel('basic reproduction number R$_0$')
a.set_ylabel('outbreak size Ω')

ia.set_xscale('log')
ia.set_yscale('log')
ia.set_xlim(1, 40)
ia.set_ylim(1e-7, 1.5)
ia.set_xticks([1, 2, 5, 10, 20, 40])
ia.set_xticklabels(['1', '2', '5', '10', '20', '40'])
ia.set_yticks([1e-6, 1e-4, 1e-2, 1])
ia.text(38, 1, r'Ω$^{(p)}$ = 1-(2R$_0^{-p}$-1)$^{1/p}$', ha='right', va='top')
IT = lambda x, y, t, i, **kw: ia.text(x, y, t, fontdict={'color': colors[i]}, **kw)
p0_label = IT(13, 1.5/13**2, r'p $\rightarrow$ 0', 0, ha='center', va='bottom', rotation_mode='anchor')
IT(29, 1.6e-7, 'p = 0.2', 4, rotation=90, ha='left', va='bottom')
IT(8.7, 1.6e-7, 'p = 1/3', 1, rotation=90, ha='left', va='bottom')
ia.set_xlabel('R$_0$', labelpad=1)
ia.set_ylabel('1-Ω', labelpad=1)
ia.minorticks_off()

b.legend(handles=handles, loc='lower right', fontsize='small')
b.set_xlim(1, 10)
b.set_xticks([1, 2, 4, 6, 8, 10])
b.set_ylim(-0.065, 0.015)
b.set_xlabel('basic reproduction number R$_0$')
b.set_ylabel('rel. err.')
b.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
T = lambda x, y, s, i, **kw: b.text(x, y, s, fontdict={'color': colors[i]}, **kw)
T(8.1, 0.002, 'p = 1/3', 1, va='bottom')
T(3.0, -0.031, 'p = 0.2', 4, ha='center', va='top')
T(9.9, -0.013, r'p $\rightarrow$ 0', 0, ha='right', va='top')

fig.tight_layout()
fig.canvas.draw()
(x1, y1), (x2, y2) = ia.transData.transform([(5, 1/5**2), (30, 1/30**2)])
p0_label.set_rotation(np.degrees(np.arctan2(y2-y1, x2-x1)))
fig.text(0.005, 0.995, PANELS[0], fontsize=16, va='top')
fig.text(b.get_position().x0-0.075, 0.995, PANELS[1], fontsize=16, va='top')
out = sys.argv[1] if len(sys.argv) > 1 else './figures/SIR_logmean_bounds.pdf'
fig.savefig(out, dpi=150)
