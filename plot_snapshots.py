"""
plot_snapshots.py -- snapshot panels of single runs.

PURPOSE
-------
For each run in a data file, one figure with the state at the five stored
times (columns):

    top row     joint probability density |Psi(x1, x2)|^2
                (horizontal axis x1, vertical axis x2)
    middle row  marginal densities rho_1(x) (blue) and rho_2(x) (red)
    bottom row  relative-coordinate Wigner function W_rel(r, p_rel),
                r = x1 - x2 horizontal, p_rel vertical, computed from the
                stored wavefunction with sn2b.relative_wigner

Colour scales are common to all columns of a figure. The Wigner colour scale
is symmetric about zero, so negative values (blue) are visible as such.

USAGE
-----
    python plot_snapshots.py data/equal_mass_<tag>.npz           # 8 figures
    python plot_snapshots.py data/mass_scan_soliton_<tag>.npz    # one per stored ratio
    python plot_snapshots.py <file> --x-window 20 --p-window 5
    python plot_snapshots.py data/mass_scan_soliton_<tag>.npz --ratios 3   # one ratio only

INPUT
-----
The name of a data file written by run_equal_mass.py or run_mass_scan.py.
The wavefunctions are read from the snapshot files that belong to it
(<stem>_snapshots_<profile>.npz, see sn2b_io.load_snapshots).

OUTPUT
------
figures/fig_snapshots_<profile>_<state>.pdf                   (equal masses)
figures/fig_snapshots_<profile>_product_mass_ratio_<r>.pdf    (runs of a mass scan,
                                                              also at ratio 1)
The minimum of W_rel over the five snapshots is printed for each run.

REQUIREMENTS
------------
sn2b.py, sn2b_io.py and plotstyle.py in the same directory, jax, numpy, matplotlib.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

import plotstyle
import sn2b
import sn2b_io
from sn2b import jnp


def plot_run(psi_snap, t_snap, x, mu1, mu2, path, x_window, p_window):
    """Draw the figure for the snapshots psi_snap[(n_t, n, n)] of one run.

    psi_snap[c][i, j] = Psi(x_i, x_j) at time t_snap[c]; mu1, mu2 enter the
    definition of the relative momentum. Returns min W_rel over the snapshots.

    x        : (n,) stored grid; the Grid is rebuilt with L = n dx.
    path     : output PDF path.
    x_window : plot |x1|, |x2|, |r| <= x_window.
    p_window : plot |p_rel| <= p_window.
    The Wigner function is evaluated on the full grid and cropped for the
    plot; the returned minimum is taken over the full (r, p) grid, not over
    the plotted window.
    """
    # --- Wigner functions of all snapshots (double precision) ------------------
    dx = x[1] - x[0]
    grid = sn2b.make_grid(len(x), len(x) * dx)
    wigner = sn2b.make_wigner(grid)
    # Snapshots are stored in single precision; the Wigner transform runs in double.
    wig = [np.asarray(wigner(jnp.asarray(p, dtype=jnp.complex128), mu1, mu2)[2]) for p in psi_snap]
    p_grid = np.asarray(sn2b.wigner_momentum_grid(grid))

    # Common colour scales over all snapshots.
    w_max = max(np.max(np.abs(w)) for w in wig)
    rho_max = max(np.max(np.abs(p) ** 2) for p in psi_snap)
    # Plot windows in position and momentum.
    sel = np.abs(x) <= x_window
    psel = np.abs(p_grid) <= p_window
    ext_x = plotstyle.pixel_extent(x[sel])
    ext_p = plotstyle.pixel_extent(p_grid[psel])

    # --- one column per snapshot; rows share their axes ------------------------
    nt = len(t_snap)
    fig, axes = plt.subplots(3, nt, figsize=(3.3 * nt, 9.2), sharex="row", sharey="row",
                             gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    marg_max = 0.0
    for c, (psi, t) in enumerate(zip(psi_snap, t_snap)):
        rho = np.abs(psi) ** 2
        rho1, rho2 = rho.sum(axis=1) * dx, rho.sum(axis=0) * dx   # marginals of particle 1, 2
        marg_max = max(marg_max, rho1.max(), rho2.max())

        # Top: joint density. rho[i, j] has x1 on the first index; imshow puts
        # the first index on the vertical axis, hence the transpose.
        ax = axes[0, c]
        im_rho = ax.imshow(rho[np.ix_(sel, sel)].T, origin="lower", extent=ext_x + ext_x, cmap="magma",
                           vmin=0.0, vmax=rho_max, aspect="equal", rasterized=True)
        ax.set_title(rf"$t={t:g}$")
        ax.set_xlabel(r"$x_1$")

        # Middle: marginal densities.
        ax = axes[1, c]
        for rho_i, col, lab in ((rho1, plotstyle.PARTICLE_COLOR[0], r"$\rho_1$"),
                                (rho2, plotstyle.PARTICLE_COLOR[1], r"$\rho_2$")):
            ax.plot(x[sel], rho_i[sel], color=col, label=lab)
            ax.fill_between(x[sel], rho_i[sel], color=col, alpha=0.25, lw=0)
        ax.set_xlabel(r"$x$")
        ax.set_xlim(x[sel][0], x[sel][-1])

        # Bottom: relative Wigner function. wig[c][i_r, i_p]; transpose puts r
        # on the horizontal and p_rel on the vertical axis.
        ax = axes[2, c]
        im_w = ax.imshow(wig[c][np.ix_(sel, psel)].T, origin="lower", extent=ext_x + ext_p, cmap="RdBu_r",
                         vmin=-w_max, vmax=w_max, aspect="auto", rasterized=True)
        ax.set_xlabel(r"$r=x_1-x_2$")

    # --- labels and colour bars ------------------------------------------------
    axes[0, 0].set_ylabel(r"$x_2$")
    axes[1, 0].set_ylabel(r"$\rho_{1,2}(x)$")
    axes[1, 0].set_ylim(0.0, 1.08 * marg_max)
    axes[1, 0].legend(loc="upper left", frameon=False, handlelength=1.2)
    axes[2, 0].set_ylabel(r"$p_{\rm rel}$")
    fig.colorbar(im_rho, ax=axes[0, :], pad=0.012, fraction=0.025, label=r"$|\Psi|^2$")
    fig.colorbar(im_w, ax=axes[2, :], pad=0.012, fraction=0.025, label=r"$W_{\rm rel}$")
    # An invisible colour bar keeps the middle row as wide as the image rows.
    fig.colorbar(im_w, ax=axes[1, :], pad=0.012, fraction=0.025).ax.set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    return float(min(w.min() for w in wig))


def main():
    """Load the snapshots of one data file and draw one figure per run.

    The snapshot files are found and checked by sn2b_io.load_snapshots.
    With --ratios only runs whose mu1/mu2 equals one of the given values
    (to 1e-9) are drawn. The output name carries the mass ratio for every
    run of a mass scan and for any run with unequal masses.
    """
    # --- options and snapshots ----------------------------------------------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="data file from run_equal_mass.py or run_mass_scan.py")
    ap.add_argument("--x-window", type=float, default=12.0, help="plot |x| and |r| up to this value")
    ap.add_argument("--p-window", type=float, default=4.0, help="plot |p_rel| up to this value")
    ap.add_argument("--ratios", type=float, nargs="*", default=None,
                    help="draw only the runs with these mass ratios mu1/mu2 (default: all stored runs)")
    a = ap.parse_args()

    plotstyle.apply()
    os.makedirs("figures", exist_ok=True)
    runs, t_snap, x = sn2b_io.load_snapshots(a.file)
    from_mass_scan = os.path.basename(a.file).startswith("mass_scan")
    if a.ratios is not None:                      # keep only the requested mass ratios
        runs = [r for r in runs if any(abs(r["mu1"] / r["mu2"] - q) < 1e-9 for q in a.ratios)]
        if not runs:
            raise SystemExit(f"no stored snapshot has a mass ratio in {a.ratios}")
    for run in runs:
        # Runs of a mass scan always carry their mass ratio in the file name,
        # also at ratio 1: a mass scan may use other parameters than the
        # equal-mass baseline and must not overwrite its figures.
        name = f"{run['profile']}_{run['state']}"
        if from_mass_scan or run["mu1"] != run["mu2"]:
            name += f"_mass_ratio_{run['mu1'] / run['mu2']:g}"
        path = f"figures/fig_snapshots_{name}.pdf"
        w_min = plot_run(run["psi"], t_snap, x, run["mu1"], run["mu2"], path, a.x_window, a.p_window)
        print(f"saved {path}   (min W_rel = {w_min:+.3f})")

if __name__ == "__main__":
    main()
