from theory import *

import matplotlib.ticker as mtick


fig, axs = pl.subplots(2,3,figsize=(7,4))
#pl.show()
#sys.exit(0)
#plot_epidemic(1.1,axs=axs)
#plot_epidemic(1.4,axs=axs)
#plot_epidemic(1.8,axs=axs)
plot_epidemic(1.1,axs=axs[:,0])
plot_epidemic(1.7,axs=axs[:,1])
plot_epidemic(2.3,axs=axs[:,2],plot_final_size_guides=True)
#plot_pade_approximation(1.9)

axs[0,0].set_ylabel('recovered r(t)',labelpad=-15)
axs[1,0].set_ylabel('prevalence j(t)',labelpad=-17.25)
axs[1,1].set_xlabel('t (generation time)')
leg = axs[-1,-1].legend()
#align_legend_right(leg)
for i, ax in enumerate(axs.ravel()):
    decimals = 0 if i != 3 else 1
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1,decimals=decimals))
    if i == 4:
        ax.set_ylim(0,0.12)
    elif i == 5:
        ax.set_ylim(0,0.22)
    ax.set_yticks(ax.get_ylim())


fig.tight_layout()
fig.savefig('./figures/Fig3a.pdf')



plot_t_inflection()
pl.gcf().savefig('./figures/Fig3b.pdf')


pl.show()
