import matplotlib
matplotlib.use('Agg')
from paper_style import use_paper_style
use_paper_style(font='Arial')  # the font of the composite Fig. 1

from theory import *


ax = plot_outbreak_reduction([1.1,1.7,2.3,5])
ax.get_figure().savefig('./figures/outbreak_size_reduction.pdf')
