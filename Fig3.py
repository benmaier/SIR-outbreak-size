import matplotlib
matplotlib.use('Agg')
from paper_style import use_paper_style
use_paper_style()

from theory import *

import matplotlib.ticker as mtick
from matplotlib.gridspec import GridSpec

R0s_panels = [1.1, 2.0, 4.0]
r_ylims = [0.2, 1.0, 1.1]
j_ylims = [0.006, 0.16, 0.42]

fig = pl.figure(figsize=(10,4))
outer = GridSpec(1, 2, figure=fig, width_ratios=[3, 1.05], wspace=0.3, left=0.045, right=0.99, top=0.9, bottom=0.13)
gs = outer[0].subgridspec(2, 3, wspace=0.28, hspace=0.32)
axs = np.array([[fig.add_subplot(gs[i,j]) for j in range(3)] for i in range(2)])
iax = fig.add_subplot(outer[1])

for k, R0 in enumerate(R0s_panels):
    plot_epidemic(R0, axs=axs[:,k], plot_final_size_guides=(k==2))

axs[0,0].set_ylabel('recovered r(t)',labelpad=-15)
axs[1,0].set_ylabel('prevalence j(t)',labelpad=-17.25)
axs[1,1].set_xlabel('t (generation time)')
leg = axs[-1,-1].legend()
for k in range(3):
    axs[0,k].set_ylim(0, r_ylims[k])
    axs[1,k].set_ylim(0, j_ylims[k])
    axs[0,k].yaxis.set_major_formatter(mtick.PercentFormatter(1,decimals=0))
    axs[1,k].yaxis.set_major_formatter(mtick.PercentFormatter(1,decimals=1 if k==0 else 0))
    for ax in axs[:,k]:
        ax.set_yticks(ax.get_ylim())

_, R0s, t_exact, t_new, t_sigmoid, t_pm = plot_t_inflection(iax=iax)

fig.text(0.005, 0.995, 'a', fontsize=16, va='top', ha='left')
fig.text(iax.get_position().x0 - 0.075, 0.995, 'b', fontsize=16, va='top', ha='left')
fig.savefig('./figures/outbreak_dynamics_and_inflection.pdf')

err_new = np.abs(1-t_new/t_exact)
err_km = np.abs(1-t_sigmoid/t_exact)
err_pm = np.abs(1-t_pm/t_exact)
print('relative error of the time of peak prevalence')
for lim in (6, 20, 21, 101):
    m = R0s <= lim
    print(f'max for R0 <= {lim}: G {err_new[m].max():.4f}, M_1/3 {err_pm[m].max():.5f}, KM {err_km[m].max():.4f}')
for R0 in (6, 21, 101):
    k = np.argmin(np.abs(R0s-R0))
    print(f'at R0 = {R0s[k]:g}: G {err_new[k]:.4f}, M_1/3 {err_pm[k]:.5f}, KM {err_km[k]:.4f}')
