"""
plot_dynamics.py -- entanglement entropy and Schmidt spectrum versus time.

PURPOSE
-------
One figure comparing the four initial states and the two single-particle
profiles at equal masses:

    (a)       von Neumann entropy S_vN(t) of all eight runs; the dotted line
              marks ln 2, the entropy of a two-mode Bell-like state
    (b)-(e)   sqrt(lambda_k(t)) for the three largest Schmidt eigenvalues,
              one panel per initial state Psi_I .. Psi_IV

Colour distinguishes the initial state in (a) and the Schmidt mode in (b)-(e);
dashed lines are Gaussian wavepackets, solid lines stationary SN profiles.

USAGE
-----
    python plot_dynamics.py data/equal_mass_<tag>.npz
    python plot_dynamics.py data/equal_mass_<tag>.npz --tmax 20 --out fig_dynamics_t20

INPUT
-----
A file written by run_equal_mass.py (arrays t, svn, schmidt, profiles, states).

OUTPUT
------
figures/<out>.pdf (default fig_dynamics.pdf).

REQUIREMENTS
------------
plotstyle.py in the same directory, numpy, matplotlib.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plotstyle


def main():
    """Read one equal-mass file and draw the entropy / Schmidt-spectrum figure.

    The run index is recovered from the stored `profiles` and `states`
    (b = len(states) * profile + state), so files with a subset of runs
    also work as long as each state needed for a panel is present.
    """
    # --- options and data ---------------------------------------------------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="data file from run_equal_mass.py")
    ap.add_argument("--tmax", type=float, default=None, help="plot up to this time (default: full run)")
    ap.add_argument("--out", default="fig_dynamics", help="output name without extension")
    a = ap.parse_args()

    plotstyle.apply()
    data = np.load(a.file)
    t, svn, lam = data["t"], data["svn"], data["schmidt"]
    profiles, states = list(data["profiles"]), list(data["states"])
    run = lambda p, s: len(states) * profiles.index(p) + states.index(s)   # index convention of the driver
    t_end = t[-1] if a.tmax is None else a.tmax

    # --- layout: wide entropy panel on top, 2 x 2 Schmidt panels below ----------
    fig = plt.figure(figsize=(11.5, 10.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1], hspace=0.32, wspace=0.08)

    # --- (a) entropy -----------------------------------------------------------
    ax_s = fig.add_subplot(gs[0, :])
    for s in states:
        for p in profiles:
            ax_s.plot(t, svn[run(p, s)], color=plotstyle.STATE_COLOR[s], ls=plotstyle.PROFILE_STYLE[p])
    ax_s.axhline(np.log(2), color="0.6", lw=0.8, ls=":")
    ax_s.set_xlabel(r"$t$")
    ax_s.set_ylabel(r"$S_{\rm vN}$")
    ax_s.set_xlim(t[0], t_end)
    ax_s.set_ylim(bottom=-0.03)
    handles = [Line2D([], [], color=plotstyle.STATE_COLOR[s], label=plotstyle.STATE_LABEL[s]) for s in states]
    handles += [Line2D([], [], color="k", ls=plotstyle.PROFILE_STYLE[p], label=plotstyle.PROFILE_LABEL[p]) for p in profiles]
    ax_s.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                columnspacing=1.2, handlelength=1.8)
    ax_s.set_title("(a)", loc="left", pad=4)

    # --- (b)-(e) Schmidt spectrum, one panel per state --------------------------
    for i, s in enumerate(states):
        ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        for k in range(3):
            for p in profiles:
                # The floor only keeps the logarithmic axis finite at lambda = 0.
                ax.semilogy(t, np.sqrt(np.maximum(lam[run(p, s), :, k], 1e-30)),
                            color=plotstyle.MODE_COLOR[k], ls=plotstyle.PROFILE_STYLE[p])
        ax.set_ylim(1e-2, 1.3)
        ax.set_xlim(t[0], t_end)
        ax.set_title(f"({'bcde'[i]}) {plotstyle.STATE_LABEL[s]}", loc="left", pad=4)
        if i // 2 == 1:
            ax.set_xlabel(r"$t$")
        else:
            ax.set_xticklabels([])
        if i % 2 == 0:
            ax.set_ylabel(r"$\sqrt{\lambda_k}$")
        else:
            ax.set_yticklabels([])
    # Legend of the Schmidt modes, below the bottom row.
    mode_handles = [Line2D([], [], color=plotstyle.MODE_COLOR[k], label=rf"$k={k + 1}$") for k in range(3)]
    fig.legend(handles=mode_handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.065), frameon=False,
               columnspacing=1.4, handlelength=1.8)

    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/{a.out}.pdf")
    print(f"saved figures/{a.out}.pdf")


if __name__ == "__main__":
    main()
