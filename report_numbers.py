"""
report_numbers.py -- every number quoted in the text, printed from saved data.

PURPOSE
-------
No value in the manuscript is typed by hand: each one is read
off the output of this script, which reads only the saved data files and uses
the same summary table that is stored next to them (sn2b_io.summary_frame).

WHAT IS PRINTED
---------------
For every file: its parameters and provenance, then the summary table with one
row per run (entropy at t = 0, its peak and the time of the peak, its mean over
the second half of the window, its final value, final separations, conservation
of norm and energy, box diagnostics; columns documented in sn2b_io.py).
With --wigner: additionally the minimum of the relative Wigner function over
the stored snapshots of each run (slow on large grids).
For two equal-mass files: per run, the largest difference of S_vN(t) between
them on their common recorded times, over t <= 10, t <= 20 and the reported
window, and the difference of the two peaks, each taken on its own time grid
(convergence in grid, box or time step); only runs present in both files are
compared. --tmax applies to this comparison. For equal-mass files the table
also gives the time of the minimum of D_rel (column t_drel_min).

USAGE
-----
    python report_numbers.py data/equal_mass_<tag>.npz
    python report_numbers.py data/equal_mass_<tag>.npz --tmax 20 --wigner
    python report_numbers.py data/equal_mass_<a>.npz data/equal_mass_<b>.npz
    python report_numbers.py data/mass_scan_<profile>_<tag>.npz

WORKFLOW
--------
Step 6 of reproduce_all.sh calls this script on the data of steps 1-4 and
writes its output to data/numbers.txt. It reads data files only and runs no
dynamics; jax is imported only for --wigner.

REQUIREMENTS
------------
sn2b.py and sn2b_io.py in the same directory, jax, numpy, pandas.
"""

import argparse

import numpy as np
import pandas as pd

import sn2b_io

# Columns shown for the two kinds of files (the stored CSV has all of them).
EQUAL_MASS_COLUMNS = ["profile", "state", "svn_initial", "svn_peak", "t_peak", "svn_late_mean", "svn_final",
                      "dx_mean_final", "d_rel_final", "energy_drift", "p_edge_max", "p_wrap_max"]
MASS_SCAN_COLUMNS = ["profile", "mu1", "svn_peak", "t_peak", "svn_final", "pr2_peak",
                     "energy_drift", "p_edge_max"]


def min_wigner(path, t_max):
    """Minimum of W_rel over the stored snapshots with t <= t_max.

    Returns a dict (profile, state, mu1) -> minimum; runs without stored
    snapshots are absent.

    The grid is rebuilt from the stored x (n = len(x), L = n dx). The
    complex64 snapshots are promoted to complex128 before the transform;
    one jit-compiled Wigner function serves all snapshots.
    """
    import sn2b                                    # imported here: needs jax
    from sn2b import jnp

    runs, t_snap, x = sn2b_io.load_snapshots(path)
    grid = sn2b.make_grid(len(x), len(x) * (x[1] - x[0]))
    wigner = sn2b.make_wigner(grid)
    keep = t_snap <= t_max + 1e-9
    # Index [2] of the Wigner output is the array w (r and p are [0], [1]).
    return {(r["profile"], r["state"], r["mu1"]):
            min(float(jnp.min(wigner(jnp.asarray(p, dtype=jnp.complex128), r["mu1"], r["mu2"])[2]))
                for p in r["psi"][keep])
            for r in runs}


def report(path, t_max, with_wigner):
    """Print parameters, provenance and the summary table of one data file.

    path        : .npz file of run_equal_mass.py or run_mass_scan.py.
    t_max       : end of the summarised window (None: full run).
    with_wigner : also compute min W_rel over the stored snapshots.
    Equal-mass files (recognised by the array `states`) get the columns
    EQUAL_MASS_COLUMNS and t_drel_min, the time of the minimum of d_rel
    within the window; mass-scan files get MASS_SCAN_COLUMNS. Numbers below
    1e-2 in magnitude are printed with 3 significant digits, larger ones
    with 3 decimals.
    Returns (data, timeseries) for the convergence comparison.
    """
    # Tables of this file, from the stored arrays.
    data = np.load(path)
    timeseries = sn2b_io.timeseries_frame(data)
    summary = sn2b_io.summary_frame(timeseries, t_max)
    print(f"\n{path}   (window t <= {summary['t_window'].iloc[0]:g})")
    print("  parameters: " + ", ".join(f"{k}={v}" for k, v in data["params"]))
    if "provenance" in data:
        print("  provenance: " + ", ".join(f"{k}={v}" for k, v in data["provenance"]))
    # Summary table with the columns of the file type.
    columns = EQUAL_MASS_COLUMNS if "states" in data else MASS_SCAN_COLUMNS
    table = summary[columns].copy()
    if "states" in data:                      # time of the minimum of the rms relative separation D_rel
        window = timeseries[timeseries["t"] <= summary["t_window"].iloc[0] + 1e-9]
        t_min = window.loc[window.groupby(["profile", "state"])["d_rel"].idxmin(), ["profile", "state", "t"]]
        table = table.merge(t_min.rename(columns={"t": "t_drel_min"}), on=["profile", "state"], how="left")
    if with_wigner:
        w = min_wigner(path, summary["t_window"].iloc[0])
        table["min_w_rel"] = [w.get((p, s, m), np.nan)
                              for p, s, m in zip(summary["profile"], summary["state"], summary["mu1"])]
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3g}" if abs(v) < 1e-2 else f"{v:.3f}"))
    return data, timeseries


def report_convergence(pa, ta, pb, tb, t_max):
    """Difference of S_vN(t) between two files of the same driver, per run.

    A run is identified by profile, state and masses, so equal-mass files are
    compared per initial state and mass-scan files per mass ratio.

    Both tables are first restricted to t <= t_max. Pointwise differences are
    taken on the recorded times common to both files (their number is
    printed). The peak of each file is taken on that file's own time grid.
    Only the runs present in both files are compared.

    pa, pb : file names (printed only); ta, tb : time-series tables from
    `timeseries_frame`; t_max : end of the window or None.
    Masses and times are rounded to 9 decimals before matching, so that
    values written by different runs compare equal. Printed columns:
    matched_times, max |dS| for t <= 10, t <= 20 and the whole window, and
    the difference of the two peak values d_peak.
    """
    # Restrict both tables to the window; round the masses used as keys.
    if t_max is not None:
        ta, tb = ta[ta["t"] <= t_max + 1e-9], tb[tb["t"] <= t_max + 1e-9]
    ta, tb = (t.assign(mu1=t["mu1"].astype(float).round(9), mu2=t["mu2"].astype(float).round(9)) for t in (ta, tb))
    runs_a = set(map(tuple, ta[sn2b_io.RUN_LABELS].drop_duplicates().to_numpy()))
    runs_b = set(map(tuple, tb[sn2b_io.RUN_LABELS].drop_duplicates().to_numpy()))
    common = runs_a & runs_b
    if not common:
        raise SystemExit(f"{pa} and {pb} have no run in common; no comparison made")
    if common != runs_a or common != runs_b:                  # e.g. a check run of the localized product only
        keep = lambda t: t[[r in common for r in map(tuple, t[sn2b_io.RUN_LABELS].to_numpy())]]
        ta, tb = keep(ta), keep(tb)
    # Pointwise differences on the common recorded times.
    key = sn2b_io.RUN_LABELS + ["t"]
    merged = ta.assign(t=ta["t"].round(9)).merge(tb.assign(t=tb["t"].round(9)), on=key, suffixes=("_a", "_b"))
    merged["diff"] = (merged["svn_a"] - merged["svn_b"]).abs()
    peak_a = ta.groupby(sn2b_io.RUN_LABELS)["svn"].max()          # each on its own grid
    peak_b = tb.groupby(sn2b_io.RUN_LABELS)["svn"].max()
    # One row per run.
    rows = []
    for labels, run in merged.groupby(sn2b_io.RUN_LABELS, sort=False):
        rows.append({"profile": labels[0], "state": labels[1], "mu1": labels[2], "matched_times": len(run),
                     "max_dS_t10": run.loc[run["t"] <= 10, "diff"].max(),
                     "max_dS_t20": run.loc[run["t"] <= 20, "diff"].max(),
                     "max_dS_window": run["diff"].max(),
                     "d_peak": abs(peak_a[labels] - peak_b[labels])})
    window = "full run" if t_max is None else f"t <= {t_max:g}"
    print(f"\ndifference of S_vN(t), {window}: {pa}  vs  {pb}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1e}"))


def main():
    """Report every file given; compare two files of the same driver.

    The convergence comparison runs only when exactly two files are given,
    both from the same driver (both equal-mass or both mass-scan) and with
    at least one profile in common; a Gaussian scan against a stationary
    scan is therefore not compared.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="data files from run_equal_mass.py or run_mass_scan.py")
    ap.add_argument("--tmax", type=float, default=None, help="summarise t <= tmax (default: full run)")
    ap.add_argument("--wigner", action="store_true", help="also print min W_rel over the stored snapshots")
    a = ap.parse_args()

    # loaded[i] = (path, data, timeseries)
    loaded = [(p, *report(p, a.tmax, a.wigner)) for p in a.files]
    same_driver = len(loaded) == 2 and ("states" in loaded[0][1]) == ("states" in loaded[1][1])
    if same_driver and set(loaded[0][2]["profile"]) & set(loaded[1][2]["profile"]):   # not e.g. Gaussian vs stationary scan
        report_convergence(loaded[0][0], loaded[0][2], loaded[1][0], loaded[1][2], a.tmax)


if __name__ == "__main__":
    main()
