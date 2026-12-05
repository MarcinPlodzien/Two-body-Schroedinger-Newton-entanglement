"""
sn2b_io.py -- data records of the simulations as pandas DataFrames.

PURPOSE
-------
Turns the output of the drivers (run_equal_mass.py, run_mass_scan.py) into two
self-describing tables per data file and saves them as CSV:

    <stem>_timeseries.csv   one row per (run, recorded time)
    <stem>_summary.csv      one row per run

Every row carries the labels of its run and all physical and numerical
parameters, so a table can be read, filtered and plotted without any other
file. Arrays stay in .npz files: the observables and single-particle profiles in
<stem>.npz, the wavefunction snapshots in <stem>_snapshots_<profile>.npz
(`save_snapshots`, `load_snapshots`).

COLUMNS OF <stem>_timeseries.csv
--------------------------------
Run labels
    profile        "gaussian" or "soliton" (stationary SN profile)
    state          "product", "independent", "correlated", "anticorrelated"
    mu1, mu2       masses of particle 1 and particle 2
Time
    t              time
Entanglement
    svn            von Neumann entropy of the Schmidt spectrum
    purity         sum_k lambda_k^2  (linear entropy = 1 - purity)
    lambda_1..6    the six largest Schmidt eigenvalues, descending
Positions and widths
    x1, x2         <x1>, <x2>
    dx_mean        |<x1> - <x2>|
    d_rel          sqrt(<(x1 - x2)^2>), separation on the line
    d_rel_ring     the same with the minimum-image (periodic) distance
    pr1, pr2       participation ratios of the two marginal densities
Conservation
    norm           int |Psi|^2 dx1 dx2
    e_kin, e_pair, e_self, energy   terms of the conserved energy functional
Box diagnostics
    p_edge         probability in the outer fifth of the box
    p_wrap         probability with |x1 - x2| > L/2
Parameters (constant within a file, repeated on every row)
    eps, kappa, gamma, r0, sigma0, n, length, dt

COLUMNS OF <stem>_summary.csv
-----------------------------
Run labels and parameters as above, and
    svn_initial, svn_peak, t_peak, svn_late_mean (mean over the second half of
    the window), svn_final, dx_mean_final, d_rel_final, pr2_peak,
    norm_error (max |norm - 1|), energy_drift (max relative change),
    p_edge_max, p_wrap_max, t_window (end of the window summarised).

USAGE
-----
    import numpy as np, sn2b_io
    data = np.load("data/equal_mass_<tag>.npz")
    ts = sn2b_io.timeseries_frame(data)            # tidy time series
    sm = sn2b_io.summary_frame(ts)                 # one row per run
    sm20 = sn2b_io.summary_frame(ts, t_max=20.0)   # summary over t <= 20
    sn2b_io.save_frames("data/equal_mass_<tag>.npz")   # writes both CSV files

    import pandas as pd
    ts = pd.read_csv("data/equal_mass_<tag>_timeseries.csv")
    ts[(ts.profile == "soliton") & (ts.state == "product")].plot(x="t", y="svn")

Command line:  python sn2b_io.py data/*.npz   converts every file given.

WORKFLOW
--------
Called by the drivers right after they save <stem>.npz (`save_frames`,
`save_snapshots`, `refuse_overwrite`, `provenance`), and read by
report_numbers.py, plot_checks.py and plot_snapshots.py (`timeseries_frame`,
`summary_frame`, `load_snapshots`). The run labels are reconstructed from
the arrays of the .npz file (`run_labels`), so the CSV tables contain no
information that is not in the .npz file.

REQUIREMENTS
------------
numpy, pandas. Only `provenance` imports jax (to record its version); it is
called by the drivers, which need jax anyway. The tables and snapshot
readers work without jax.
"""

import sys

import numpy as np
import pandas as pd

# Scalar observables stored by the drivers, in the column order of the table.
OBSERVABLES = ("svn", "purity", "x1", "x2", "d_rel", "d_rel_ring", "pr1", "pr2", "norm",
               "e_kin", "e_pair", "e_self", "energy", "p_edge", "p_wrap")
# Parameters copied from the command line of the driver into every row.
PARAMETERS = ("eps", "kappa", "gamma", "r0", "sigma0", "n", "length", "dt")
RUN_LABELS = ["profile", "state", "mu1", "mu2"]


def run_labels(data):
    """Labels (profile, state, mu1, mu2) of every run in a driver file.

    Equal-mass files hold 8 runs with index b = 4 * profile + state and
    mu1 = mu2 = 1. Mass-scan files hold one localized-product run per mass
    ratio, with mu2 = 1 and the profile given on the command line.

    An equal-mass file is recognised by its array `states`. If the driver
    ran a subset (--profiles, --states), the arrays `profiles` and `states`
    list only the selected names and the index is b = len(states) * profile
    + state, which is the order of the loop below.

    data : mapping returned by numpy.load on a driver file.
    Returns a list of (profile, state, mu1, mu2) tuples in run order.
    """
    if "states" in data:
        return [(str(p), str(s), 1.0, 1.0) for p in data["profiles"] for s in data["states"]]
    profile = dict(data["params"])["profile"]
    return [(str(profile), "product", float(mu), 1.0) for mu in data["mu1"]]


def timeseries_frame(data):
    """Tidy time-series table of one driver file (see the module header).

    `data` is the mapping returned by numpy.load on a driver file. Observables
    missing from an older file are filled with NaN.

    Returns a DataFrame with one row per (run, recorded time), runs in the
    order of `run_labels`, columns as listed in the module header. dx_mean
    is derived here; the parameters are converted to float.
    """
    t = np.asarray(data["t"])
    params = dict(data["params"])
    frames = []
    for b, (profile, state, mu1, mu2) in enumerate(run_labels(data)):
        cols = {"profile": profile, "state": state, "mu1": mu1, "mu2": mu2, "t": t}
        for key in OBSERVABLES:
            cols[key] = np.asarray(data[key][b]) if key in data else np.full(t.shape, np.nan)
        for k in range(data["schmidt"].shape[2]):                # (runs, times, modes)
            cols[f"lambda_{k + 1}"] = np.asarray(data["schmidt"][b, :, k])
        frame = pd.DataFrame(cols)
        # Derived column |<x1> - <x2>|, placed right after x2.
        frame.insert(frame.columns.get_loc("x2") + 1, "dx_mean", np.abs(frame["x1"] - frame["x2"]))
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    for key in PARAMETERS:                                       # constant columns
        table[key] = float(params[key])
    return table


def summary_frame(timeseries, t_max=None):
    """One row per run, summarising the window t <= t_max (default: full run).

    timeseries : DataFrame from `timeseries_frame`.
    t_max      : end of the window; 1e-9 is added so that a recorded time
                 equal to t_max up to rounding is included.
    Returns a DataFrame with the columns listed in the module header.
    "Late" means t >= t_end / 2 with t_end the last time in the window.
    energy_drift is max_t |E(t) - E(0)| / |E(0)|, norm_error is
    max_t |norm(t) - 1|. Runs keep the order of the input (sort=False).
    """
    ts = timeseries if t_max is None else timeseries[timeseries["t"] <= t_max + 1e-9]
    rows = []
    for labels, run in ts.groupby(RUN_LABELS, sort=False):
        late = run[run["t"] >= 0.5 * run["t"].iloc[-1]]          # second half of the window
        energy0 = run["energy"].iloc[0]
        rows.append({
            **dict(zip(RUN_LABELS, labels)),
            "svn_initial": run["svn"].iloc[0],
            "svn_peak": run["svn"].max(),
            "t_peak": run["t"].iloc[int(run["svn"].to_numpy().argmax())],
            "svn_late_mean": late["svn"].mean(),
            "svn_final": run["svn"].iloc[-1],
            "dx_mean_final": run["dx_mean"].iloc[-1],
            "d_rel_final": run["d_rel"].iloc[-1],
            "pr2_peak": run["pr2"].max(),
            "norm_error": (run["norm"] - 1.0).abs().max(),
            "energy_drift": ((run["energy"] - energy0) / abs(energy0)).abs().max(),
            "p_edge_max": run["p_edge"].max(),
            "p_wrap_max": run["p_wrap"].max(),
            "t_window": run["t"].iloc[-1],
            **{key: run[key].iloc[0] for key in PARAMETERS},
        })
    return pd.DataFrame(rows)


def save_frames(npz_path):
    """Write <stem>_timeseries.csv and <stem>_summary.csv next to a driver file.

    Returns the two DataFrames. Ten significant digits are written, far below
    the accuracy of any quoted number and enough to redraw every curve.

    npz_path : path of the driver file <stem>.npz.
    """
    stem = npz_path[:-4] if npz_path.endswith(".npz") else npz_path
    timeseries = timeseries_frame(np.load(npz_path))
    summary = summary_frame(timeseries)
    timeseries.to_csv(f"{stem}_timeseries.csv", index=False, float_format="%.10g")
    summary.to_csv(f"{stem}_summary.csv", index=False, float_format="%.10g")
    return timeseries, summary


def save_snapshots(stem, psi_snap, t_snap, x, labels, params):
    """Store wavefunction snapshots in files of moderate size.

    psi_snap : (runs, times, n, n) complex64 array, first index of each
               wavefunction particle 1, second index particle 2.
    labels   : one (profile, state, mu1, mu2) tuple per run.
    params   : the (name, value) parameter array of the run, stored in every
               snapshot file so that `load_snapshots` can verify that the
               file belongs to the run it is loaded for.

    Runs are grouped by profile and written to <stem>_snapshots_<profile>.npz
    with arrays t_snap, x, psi_snap and the label columns state, mu1, mu2.
    Splitting by profile keeps every file below the size at which
    repositories start to warn (50 MB at 512 points per particle).

    stem : output path without suffix; t_snap : (times,) snapshot times;
    x : (n,) grid. Returns nothing.
    """
    for profile in dict.fromkeys(lab[0] for lab in labels):          # keeps order
        rows = [i for i, lab in enumerate(labels) if lab[0] == profile]
        np.savez_compressed(
            f"{stem}_snapshots_{profile}.npz", t_snap=t_snap, x=x, psi_snap=psi_snap[rows],
            params=np.asarray(params),
            state=np.array([labels[i][1] for i in rows]),
            mu1=np.array([labels[i][2] for i in rows]), mu2=np.array([labels[i][3] for i in rows]))


def load_snapshots(npz_path):
    """Snapshots belonging to the driver file `npz_path`.

    Returns (runs, t_snap, x), where `runs` is a list of dicts with keys
    profile, state, mu1, mu2, psi (array (times, n, n)). Reads the files
    written by `save_snapshots` and refuses an inconsistent set:

    * one snapshot file must exist for every profile of the run;
    * all files must share the same snapshot times and the same grid;
    * the parameters stored in each file must equal those of the run.

    Each file is opened once; the snapshot array is read into memory once
    per file. Raises FileNotFoundError or ValueError on an inconsistent set.
    """
    import os

    stem = npz_path[:-4] if npz_path.endswith(".npz") else npz_path
    parent = np.load(npz_path if npz_path.endswith(".npz") else npz_path + ".npz")
    profiles = dict.fromkeys(label[0] for label in run_labels(parent))     # profiles of the run, in order
    runs, t_snap, x = [], None, None
    for profile in profiles:
        path = f"{stem}_snapshots_{profile}.npz"
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing snapshot file {path}")
        d = np.load(path)
        if "params" not in d.files:
            raise ValueError(f"{path} was written by an older version of the code without stored parameters; rerun the driver")
        if not np.array_equal(d["params"], parent["params"]):
            raise ValueError(f"{path} was written by a run with other parameters than {npz_path}")
        if t_snap is None:
            t_snap, x = d["t_snap"], d["x"]
        elif not (np.array_equal(t_snap, d["t_snap"]) and np.array_equal(x, d["x"])):
            raise ValueError(f"{path} has other snapshot times or another grid than the other profiles")
        psi = d["psi_snap"]                       # read once: indexing the archive decompresses it each time
        for i in range(psi.shape[0]):
            runs.append({"profile": profile, "state": str(d["state"][i]), "mu1": float(d["mu1"][i]),
                         "mu2": float(d["mu2"][i]), "psi": psi[i]})
    return runs, t_snap, x


def refuse_overwrite(path, overwrite):
    """Stop a driver before it replaces an existing data file by another run.

    path : output .npz path; overwrite : value of the --overwrite flag.
    Raises SystemExit (with a message) if the file exists and overwrite is
    False; returns None otherwise. Called before any computation.
    """
    import os

    if os.path.exists(path) and not overwrite:
        raise SystemExit(f"{path} exists. Use --overwrite to replace it, or --tag to write to another file.")


def provenance(command_line):
    """(name, value) string pairs recording how a data file was produced:
    UTC date, the command line, and the versions of Python and the libraries.

    command_line : list of strings, normally sys.argv.
    Returns a (6, 2) numpy string array, stored as `provenance` in <stem>.npz.
    """
    import datetime
    import platform

    import jax

    return np.array([
        ("created_utc", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
        ("command", " ".join(command_line)),
        ("python", platform.python_version()),
        ("jax", jax.__version__),
        ("numpy", np.__version__),
        ("pandas", pd.__version__),
    ], dtype=str)


# Command line: export the CSV tables of every driver file given; without
# arguments, print the module header.
if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for path in sys.argv[1:]:
        if "_snapshots_" in path:                  # arrays only, no table to export
            continue
        ts, sm = save_frames(path)
        print(f"{path}: {len(ts)} time-series rows, {len(sm)} runs")
