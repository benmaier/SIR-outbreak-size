"""Regenerate the component plots of Fig. 2 (panels b, c, d) from the stored
results. The composite figure SEAIR.png is assembled from these by hand."""
import os
import matplotlib
matplotlib.use('Agg')
from paper_style import use_paper_style
use_paper_style(font='Arial')  # the font of the composite Fig. 2
from SEAIR_age_structured import load_and_plot_country_analyses, country_errors, plot_country_reduction

ax = load_and_plot_country_analyses()
ax[0].get_figure().savefig('./figures/SEAIR_outbreak_sizes_countries.pdf')
ax = country_errors()
ax[0].get_figure().savefig('./figures/country_errors.pdf')
ax = plot_country_reduction()
ax[0].get_figure().savefig('./figures/country_reductions.pdf')
