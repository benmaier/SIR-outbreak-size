from theory import *


ax = plot_outbreak_reduction([1.1,1.7,2.3,5])
ax.get_figure().savefig('./figures/outbreak_size_reduction.pdf')

pl.show()
