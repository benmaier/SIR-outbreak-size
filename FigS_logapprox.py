"""Appendix figure on the approximation of the logarithm (two panels that are
combined by hand into figures/logapprox.pdf)."""
import matplotlib
matplotlib.use('Agg')
from paper_style import use_paper_style
use_paper_style()

import numpy as np
from theory import pl, colors, plot_approximations

ax = plot_approximations()
ax.get_figure().savefig('./figures/log-approx.pdf')

fig, ax = pl.subplots(1, 1, figsize=(4, 3.75))
x = np.linspace(-4, 4, 1001)
ax.plot(x, 2*np.arcsinh(x/2), label='2 arsinh(x/2)')
ax.plot(x, x, ':', c='k', label='f(x)=x')
ax.plot(x, 2*np.sinh(x/2), '--', color=colors[1], label='2 sinh(x/2)')
ax.set_xlim(-4, 4)
ax.set_ylim(-4, 4)
ax.set_xlabel('x')
ax.legend()
fig.tight_layout()
fig.savefig('./figures/logapprox_sinh.pdf')
