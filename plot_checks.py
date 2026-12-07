"""
plot_checks.py -- softening length, control run without the pair potential,
and scan of the self-coupling (appendix figure).

PURPOSE
-------
One figure at equal masses. Panels (a)-(d) show the von Neumann entropy
S_vN(t) of the four initial states:

    rows      top: Gaussian wavepackets, bottom: stationary SN profiles
    left      softening length: baseline value (solid) against a second value
              (dashed)
    middle    pair coupling: baseline gamma (solid) against gamma = 0 (dotted).
              Without the pair potential the Schmidt spectrum is conserved, so
              the dotted curves stay at their initial values.

Panel (e), on the right, appears when --kappa-scan files are given. It shows
the peak entropy max_t S_vN of the localized-product collision against the
self-coupling kappa at fixed gamma, for Gaussian wavepackets and stationary
SN profiles. For kappa well above gamma the stationary profile is bound more
strongly than the pair potential can deform it.

Colour is the initial state, as in the other figures.

USAGE
-----
    python plot_checks.py data/equal_mass_<baseline>.npz \
                          data/equal_mass_<other eps>.npz \
                          data/equal_mass_<gamma 0>.npz
    python plot_checks.py <baseline> <other eps> <gamma 0> --out fig_checks
    python plot_checks.py <baseline> <other eps> <gamma 0> \\
                          --kappa-scan data/equal_mass_*gaussian-soliton-product.npz

INPUT
-----
Three files written by run_equal_mass.py. The time-series tables are built
from them with sn2b_io.timeseries_frame. The script verifies that the second
file differs from the baseline in eps only and the third in gamma only.
The --kappa-scan files are runs of the localized product for both profiles
(run_equal_mass.py --states product --kappa <value>); they must agree with
each other in every parameter except kappa.

OUTPUT
------
figures/<out>.pdf (default fig_checks.pdf). On stdout: the largest change of
the entropy in the gamma = 0 run, the largest difference between the two
softening lengths, and the table of peak entropies of the kappa scan.

REQUIREMENTS
------------
sn2b_io.py and plotstyle.py in the same directory, numpy, pandas, matplotlib.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plotstyle
import sn2b_io

PROFILES = ("gaussian", "soliton")
STATES = ("product", "independent", "correlated", "anticorrelated")


def differing_parameters(a, b):
    """Names of the run parameters in which two time-series tables differ.

    a, b : tables from sn2b_io.timeseries_frame. The parameters are constant
    within a table, so the first row is compared; a difference larger than
    1e-12 counts. Returns the names in the order of sn2b_io.PARAMETERS.
    """
    return [k for k in sn2b_io.PARAMETERS if abs(a[k].iloc[0] - b[k].iloc[0]) > 1e-12]


def curve(table, profile, state):
    """(t, S_vN) of one run, selected by its labels. Exactly one run must match.

    A repeated recorded time means that several runs (e.g. several masses)
    match the labels; the script then stops. Returns two numpy arrays.
    """
    run = table[(table["profile"] == profile) & (table["state"] == state)]
    if len(run) == 0 or run["t"].duplicated().any():
        raise SystemExit(f"expected exactly one run with profile {profile}, state {state}")
    return run["t"].to_numpy(), run["svn"].to_numpy()


def largest_difference(t_a, s_a, t_b, s_b):
    """max |s_a - s_b| on the recorded times common to both runs.

    Times are rounded to 9 decimals before matching, so that grids written
    by runs with different record spacings can be compared.
    """
    common, ia, ib = np.intersect1d(np.round(t_a, 9), np.round(t_b, 9), return_indices=True)
    if len(common) == 0:
        raise SystemExit("the two runs share no recorded time")
    return np.max(np.abs(s_a[ia] - s_b[ib]))


def main():
    """Check the input files, draw panels (a)-(d) and, if given, (e).

    Order: verify that the second file differs from the baseline in eps
    only and the third in gamma only (with gamma = 0); collect the peak
    entropies of the kappa scan after checking that its files differ only
    in kappa (and from the baseline only in kappa, n, dt); draw; print the
    diagnostics listed in the module header.
    """
    # --- options and consistency of the three main files --------------------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", help="baseline run")
    ap.add_argument("other_eps", help="run that differs from the baseline in eps only")
    ap.add_argument("gamma_zero", help="run that differs from the baseline in gamma only (gamma = 0)")
    ap.add_argument("--kappa-scan", nargs="*", default=[],
                    help="runs of the localized product at different kappa (adds panel (e))")
    ap.add_argument("--out", default="fig_checks", help="output name without extension")
    a = ap.parse_args()

    base, eps2, gam0 = (sn2b_io.timeseries_frame(np.load(p)) for p in (a.baseline, a.other_eps, a.gamma_zero))
    if differing_parameters(base, eps2) != ["eps"]:
        raise SystemExit(f"{a.other_eps} must differ from the baseline in eps only")
    if differing_parameters(base, gam0) != ["gamma"] or gam0["gamma"].iloc[0] != 0.0:
        raise SystemExit(f"{a.gamma_zero} must differ from the baseline in gamma only, with gamma = 0")
    eps_values = (base["eps"].iloc[0], eps2["eps"].iloc[0])
    gamma_base = base["gamma"].iloc[0]

    # --- kappa scan: peak entropy of the localized product per profile ----------
    scan = []                                   # rows (kappa, peak Gaussian, peak stationary)
    scans = [sn2b_io.timeseries_frame(np.load(p)) for p in a.kappa_scan if "_snapshots_" not in p]
    for table in scans:
        # Within the scan only kappa may vary (same grid, time step, state preparation).
        if [k for k in differing_parameters(scans[0], table) if k != "kappa"]:
            raise SystemExit("the --kappa-scan files must differ in kappa only")
        # Against the baseline the scan may use another resolution (grid size n and
        # time step dt: the narrow profiles at large kappa need both finer), nothing else.
        if [k for k in differing_parameters(base, table) if k not in ("kappa", "n", "dt")]:
            raise SystemExit("a --kappa-scan file differs from the baseline in more than kappa, "
                             "the grid and the time step")
        if not np.array_equal(np.round(curve(table, "gaussian", "product")[0], 9),
                              np.round(curve(scans[0], "gaussian", "product")[0], 9)):
            raise SystemExit("the --kappa-scan files have different recorded times")
        peaks = [curve(table, profile, "product")[1].max() for profile in PROFILES]
        scan.append((table["kappa"].iloc[0], *peaks))
    scan = np.array(sorted(scan))
    if len(scan) and len(set(scan[:, 0])) != len(scan):
        raise SystemExit("the --kappa-scan files contain a value of kappa twice")

    # --- layout: 2 x 2 entropy panels sharing both axes, optional column (e) -----
    plotstyle.apply()
    n_cols = 3 if len(scan) else 2
    fig = plt.figure(figsize=(5.75 * n_cols, 7.6))
    gs = fig.add_gridspec(2, n_cols, hspace=0.16, wspace=0.06, width_ratios=[1, 1, 1.15][:n_cols])
    axes = np.empty((2, 2), dtype=object)
    for row in range(2):
        for col in range(2):
            share = axes[0, 0] if (row, col) != (0, 0) else None
            axes[row, col] = fig.add_subplot(gs[row, col], sharex=share, sharey=share)
            if col == 1:
                axes[row, col].tick_params(labelleft=False)     # shared entropy axis
            if row == 0:
                axes[row, col].tick_params(labelbottom=False)   # shared time axis
    # --- (a)-(d) entropy curves; collect the two printed diagnostics -----------
    max_drift, max_eps_difference = 0.0, 0.0
    for row, profile in enumerate(PROFILES):
        for state in STATES:
            colour = plotstyle.STATE_COLOR[state]
            t, s_base = curve(base, profile, state)
            # Left column: two softening lengths.
            axes[row, 0].plot(t, s_base, color=colour, ls="-")
            axes[row, 0].plot(*curve(eps2, profile, state), color=colour, ls="--")
            max_eps_difference = max(max_eps_difference, largest_difference(t, s_base, *curve(eps2, profile, state)))
            # Right column: with and without the pair potential.
            t0, s0 = curve(gam0, profile, state)
            axes[row, 1].plot(t, s_base, color=colour, ls="-")
            axes[row, 1].plot(t0, s0, color=colour, ls=":", lw=2.4)
            max_drift = max(max_drift, np.max(np.abs(s0 - s0[0])))
        for col in (0, 1):
            axes[row, col].set_title(f"({'abcd'[2 * row + col]}) {plotstyle.PROFILE_LABEL[profile]}", loc="left", pad=4)
            axes[row, col].set_xlim(t[0], t[-1])
        axes[row, 0].set_ylabel(r"$S_{\rm vN}$")
    for col in (0, 1):
        axes[1, col].set_xlabel(r"$t$")
    axes[0, 0].set_ylim(bottom=-0.05)

    # Legends: states above the figure, line styles above the top panels (clear of the curves).
    state_handles = [Line2D([], [], color=plotstyle.STATE_COLOR[s], label=plotstyle.STATE_LABEL[s]) for s in STATES]
    fig.legend(handles=state_handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.94), frameon=False,
               columnspacing=1.4, handlelength=1.8)
    axes[0, 0].legend(handles=[Line2D([], [], color="k", ls="-", label=rf"$\epsilon={eps_values[0]:g}$"),
                               Line2D([], [], color="k", ls="--", label=rf"$\epsilon={eps_values[1]:g}$")],
                      loc="lower right", bbox_to_anchor=(1.0, 0.98), frameon=False, ncol=2, columnspacing=1.0,
                      borderaxespad=0.0)
    axes[0, 1].legend(handles=[Line2D([], [], color="k", ls="-", label=rf"$\gamma={gamma_base:g}$"),
                               Line2D([], [], color="k", ls=":", lw=2.4, label=r"$\gamma=0$")],
                      loc="lower right", bbox_to_anchor=(1.0, 0.98), frameon=False, ncol=2, columnspacing=1.0,
                      borderaxespad=0.0)

    # --- (e) peak entropy of the localized product versus kappa -----------------
    if len(scan):
        # A narrow empty sub-column leaves room for the axis label of panel (e).
        gs_e = gs[:, 2].subgridspec(1, 2, width_ratios=[0.25, 1], wspace=0.0)
        ax = fig.add_subplot(gs_e[0, 1])
        colour = plotstyle.STATE_COLOR["product"]
        ax.plot(scan[:, 0], scan[:, 1], "s", ls=plotstyle.PROFILE_STYLE["gaussian"], color=colour, mfc="w", ms=7,
                label=plotstyle.PROFILE_LABEL["gaussian"])
        ax.plot(scan[:, 0], scan[:, 2], "o", ls=plotstyle.PROFILE_STYLE["soliton"], color=colour, ms=7,
                label=plotstyle.PROFILE_LABEL["soliton"])
        ax.set_xlabel(r"$\kappa$")
        ax.set_ylabel(r"$\max_t S_{\rm vN}$")
        ax.set_ylim(bottom=0.0)
        ax.legend(frameon=False, loc="best")
        # gamma is read from the scan itself (checked above to equal the baseline value).
        ax.set_title("(e) " + plotstyle.STATE_LABEL["product"] + rf", $\gamma={scans[0]['gamma'].iloc[0]:g}$",
                     loc="left", pad=4)

    # --- save and print the diagnostics -------------------------------------------
    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/{a.out}.pdf")
    print(f"saved figures/{a.out}.pdf")
    if len(scan):
        print("kappa scan, peak S_vN of the localized product (kappa, Gaussian, stationary profile):")
        for kappa, s_gauss, s_sol in scan:
            print(f"  {kappa:6.2f} {s_gauss:8.3f} {s_sol:8.3f}")
    print(f"gamma = 0: largest change of S_vN over the run, all eight runs: {max_drift:.1e}")
    print(f"largest |S_vN(eps = {eps_values[1]:g}) - S_vN(eps = {eps_values[0]:g})| over the run: {max_eps_difference:.2f}")


if __name__ == "__main__":
    main()
