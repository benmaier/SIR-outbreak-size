import matplotlib
matplotlib.use('Agg')
from paper_style import use_paper_style
use_paper_style(font='Arial')  # the font of the composite Fig. 1

from theory import *

axf = plot_final()
axf.get_figure().savefig('./figures/comparison_outbreak_size.pdf')
