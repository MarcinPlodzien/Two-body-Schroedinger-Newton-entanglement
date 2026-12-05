"""
plotstyle.py -- matplotlib settings, colours and labels shared by all figures.

PURPOSE
-------
One place for the visual conventions, so that every figure of the paper uses
the same colour for the same initial state, the same line style for the same
single-particle profile, and the same font sizes.

USAGE
-----
    import plotstyle
    plotstyle.apply()                       # once, before creating a figure
    colour = plotstyle.STATE_COLOR["product"]

CONVENTIONS
-----------
colour      initial state (Psi_I .. Psi_IV), or Schmidt mode k = 1, 2, 3
line style  single-particle profile: dashed = Gaussian, solid = stationary SN
blue / red  particle 1 / particle 2 in plots of marginal densities

The palette is Paul Tol's "muted" scheme, distinguishable under the common
forms of colour blindness. The non-interactive Agg backend is selected, so the
scripts run without a display.

WORKFLOW
--------
Imported by every plot_*.py script. Those scripts import matplotlib.pyplot
before this module; matplotlib (version 3 and later) still accepts the
switch to Agg at that point because no figure exists yet.

REQUIREMENTS
------------
matplotlib.
"""

import matplotlib

matplotlib.use("Agg")                      # no display needed; must precede pyplot
import matplotlib.pyplot as plt

# Keys are the state names of sn2b.STATE_NAMES.
STATE_COLOR = {
    "product": "#332288",         # Psi_I   indigo
    "independent": "#CC6677",     # Psi_II  rose
    "correlated": "#117733",      # Psi_III green
    "anticorrelated": "#DDCC77",  # Psi_IV  sand
}
STATE_LABEL = {
    "product": r"$\Psi_{\rm I}$",
    "independent": r"$\Psi_{\rm II}$",
    "correlated": r"$\Psi_{\rm III}$",
    "anticorrelated": r"$\Psi_{\rm IV}$",
}
# Keys are the profile names used by the drivers.
PROFILE_STYLE = {"gaussian": "--", "soliton": "-"}
PROFILE_LABEL = {"gaussian": "Gaussian", "soliton": "stationary SN profile"}
PARTICLE_COLOR = ("#4477AA", "#EE6677")            # particle 1, particle 2
MODE_COLOR = ("#332288", "#CC6677", "#117733")     # Schmidt modes k = 1, 2, 3


def apply():
    """Set fonts, line widths and save options for publication figures.

    Updates matplotlib.rcParams globally: serif text with Computer Modern
    mathtext, ticks inside the axes, and savefig with a tight bounding box
    at 300 dpi (affects rasterised parts only; the PDFs are vector output).
    Call once before creating a figure. Returns None.
    """
    plt.rcParams.update({
        "font.size": 15, "axes.labelsize": 17, "axes.titlesize": 15,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
        "font.family": "serif", "mathtext.fontset": "cm",
        "axes.linewidth": 0.9, "lines.linewidth": 1.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def pixel_extent(axis_values):
    """[first - h/2, last + h/2] for a uniform axis: the outer edges of the
    first and last pixel, as `imshow(extent=...)` expects.

    axis_values : 1D array of equally spaced pixel centres, ascending, with
    spacing h. Returns a list of two floats; concatenate two such lists to
    form the four-element extent of a 2D image.
    """
    h = axis_values[1] - axis_values[0]
    return [axis_values[0] - h / 2, axis_values[-1] + h / 2]
