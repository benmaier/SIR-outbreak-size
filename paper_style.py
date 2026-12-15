"""Matplotlib style shared by the figure scripts of the paper."""
import pathlib
import matplotlib
import matplotlib.style

STYLE_FILE = pathlib.Path(__file__).resolve().parent / 'paper.mplstyle'

# colour and marker sequences of the figures
COLORS = ['#00997D', '#a20252', '#cc5803', '#47af36', '#745296', '#555555', '#f5cc00']
MARKERS = ['s', 'd', 'o', 'v', '*', '^', '>', 'h', 'p', 'P']

def use_paper_style(font=None):
    """Apply the style of the paper's figures.

    The figures were made with a Helvetica clone. If it is not installed,
    Matplotlib falls back to the next font in the list.
    """
    matplotlib.rcdefaults()
    matplotlib.style.use(str(STYLE_FILE))
    if font is not None:
        matplotlib.rcParams['font.sans-serif'] = [font, 'Helvetica', 'Arial', 'DejaVu Sans']
