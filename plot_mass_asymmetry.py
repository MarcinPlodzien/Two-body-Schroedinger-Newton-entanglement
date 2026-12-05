"""
plot_mass_asymmetry.py -- mass-ratio scan of the localized-product collision.

PURPOSE
-------
One figure from the two mass scans (Gaussian and stationary SN profiles):

    (a), (c)  participation ratio PR = 1 / int rho_2^2 dx of the LIGHT
              particle (particle 2) versus time and mass ratio mu1/mu2, for
              Gaussian (a) and stationary SN (c) profiles. PR grows when the
              light particle's density broadens or fragments.
    (b), (d)  von Neumann entropy S_vN(t) for the same runs.
    (e)       peak entropy max_t S_vN versus mass ratio for both profiles.

The two PR maps share one colour scale, and so do the two entropy maps.

USAGE
-----
    python plot_mass_asymmetry.py data/mass_scan_gaussian_<tag>.npz \
                                  data/mass_scan_soliton_<tag>.npz
    python plot_mass_asymmetry.py <gaussian file> <soliton file> --out fig_mass_asymmetry_eps0.5

INPUT
-----
Two files written by run_mass_scan.py with the same time grid and the same
mass ratios (arrays t, mu1, pr2, svn).

OUTPUT
------
figures/<out>.pdf (default fig_mass_asymmetry.pdf).

The script refuses the input if the first file is not a Gaussian scan, the
second not a stationary-profile scan, or if the two differ in any parameter
other than the profile and the tag.

REQUIREMENTS
------------
plotstyle.py in the same directory, numpy, matplotlib.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

import plotstyle


def main():
    """Check the two mass-scan files for consistency and draw the figure.

    Maps (a)-(d) use pcolormesh with nearest shading, so each cell is
    centred on its recorded time and mass ratio. Panel (e) is the maximum
    over the recorded times of each row of svn.
    """
    # --- options and data ---------------------------------------------------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gaussian", help="mass-scan file with Gaussian profiles")
    ap.add_argument("soliton", help="mass-scan file with stationary SN profiles")
    ap.add_argument("--out", default="fig_mass_asymmetry", help="output name without extension")
    a = ap.parse_args()

    plotstyle.apply()
    gauss, sol = np.load(a.gaussian), np.load(a.soliton)
    # Each file must hold the profile its panel is labelled with.
    par_g, par_s = dict(gauss["params"]), dict(sol["params"])
    if par_g["profile"] != "gaussian" or par_s["profile"] != "soliton":
        raise SystemExit("first file must be the Gaussian scan, second file the stationary-profile scan")
    # Both scans must share the axes of the maps and all other parameters.
    if not (np.array_equal(gauss["t"], sol["t"]) and np.allclose(gauss["mu1"], sol["mu1"])):
        raise SystemExit("the two files have different time grids or mass ratios")
    differing = [k for k in par_g if k not in ("profile", "tag") and par_g[k] != par_s.get(k)]
    if differing:
        raise SystemExit(f"the two scans differ in {differing}")
    t, mu = gauss["t"], gauss["mu1"]

    # --- layout: 2 x 2 maps on the left, panel (e) spanning the right column ---
    fig = plt.figure(figsize=(16.5, 7.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], hspace=0.12, wspace=0.42)
    pr_max = max(gauss["pr2"].max(), sol["pr2"].max())      # common colour scales
    s_max = max(gauss["svn"].max(), sol["svn"].max())

    # --- (a)-(d) maps: rows = profile, columns = quantity -----------------------
    for row, (d, label) in enumerate(((gauss, "Gaussian"), (sol, "SN profile"))):
        for col, (key, vmax, cmap, cbl) in enumerate((("pr2", pr_max, "inferno", r"PR of $\rho_2$"),
                                                       ("svn", s_max, "viridis", r"$S_{\rm vN}$"))):
            ax = fig.add_subplot(gs[row, col])
            # d[key] has shape (mass ratios, times): rows of the map are mass ratios.
            im = ax.pcolormesh(t, mu, d[key], cmap=cmap, vmin=0.0, vmax=vmax, shading="nearest", rasterized=True)
            fig.colorbar(im, ax=ax, pad=0.02, label=cbl)
            ax.set_title(f"({'abcd'[2 * row + col]}) {label}", loc="left", pad=4)
            ax.set_ylabel(r"$\mu_1/\mu_2$")
            if row == 1:
                ax.set_xlabel(r"$t$")
            else:
                ax.set_xticklabels([])

    # --- (e) peak entropy --------------------------------------------------------
    ax = fig.add_subplot(gs[:, 2])
    ax.plot(mu, gauss["svn"].max(axis=1), "s--", color=plotstyle.PARTICLE_COLOR[1], ms=5, label="Gaussian")
    ax.plot(mu, sol["svn"].max(axis=1), "o-", color=plotstyle.PARTICLE_COLOR[0], ms=5, label="stationary SN profile")
    ax.set_xlabel(r"$\mu_1/\mu_2$")
    ax.set_ylabel(r"$\max_t S_{\rm vN}$")
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("(e)", loc="left", pad=4)

    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/{a.out}.pdf")
    print(f"saved figures/{a.out}.pdf")


if __name__ == "__main__":
    main()
