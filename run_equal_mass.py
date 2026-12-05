"""
run_equal_mass.py -- equal-mass dynamics of the four initial states.

PURPOSE
-------
Produces the data behind the snapshot figures (joint density, marginals,
relative Wigner function), the entropy / Schmidt-spectrum figure and the scans
in the softening length eps and the couplings kappa, gamma.

WHAT IS COMPUTED
----------------
Runs with mu1 = mu2 = 1, advanced together as one vmapped batch. By default
all eight combinations of two profiles and four initial states; --profiles and
--states select a subset (the run index then counts the selected ones only):

    run index b = 4 * profile + state
    profile : 0 = "gaussian"  Gaussian of width sigma0
              1 = "soliton"   stationary SN profile (ground state of the
                              single-particle SN equation at the given kappa)
    state   : 0 = "product"         Psi_I   = phi_L(x1) phi_R(x2)
              1 = "independent"     Psi_II  = [phi_L + phi_R](x1) [phi_L + phi_R](x2)
              2 = "correlated"      Psi_III = phi_L phi_L + phi_R phi_R
              3 = "anticorrelated"  Psi_IV  = phi_L phi_R + phi_R phi_L

with phi_L/R centred at -r0/2 and +r0/2. The model and the method are
described in sn2b.py.

USAGE
-----
    python run_equal_mass.py                      # default parameters
    python run_equal_mass.py --eps 0.5            # other softening length
    python run_equal_mass.py --kappa 2            # other self-coupling
    python run_equal_mass.py --gamma 0            # pair potential switched off
    python run_equal_mass.py --kappa 4 --states product --n 1024   # one state only
    python run_equal_mass.py --n 1024 --dt 0.005  # convergence run
    python run_equal_mass.py --help               # all options

OUTPUT
------
data/equal_mass_<tag>.npz, where <tag> lists eps, kappa, gamma, n, L, dt
(or is given by --tag); a run restricted by --profiles or --states gets the
selected names appended to the default tag. Arrays, with B = 8 runs (fewer
for a subset), R recorded times, n grid points:

    t            (R,)          recorded times, spacing --record-dt
    svn, purity, x1, x2, d_rel, d_rel_ring, pr1, pr2, norm, e_kin, e_pair,
    e_self, energy, p_edge, p_wrap
                 (B, R)        observables, defined in sn2b.observables
    schmidt      (B, R, 6)     six largest Schmidt eigenvalues
    x            (n,)          grid
    profiles, states           names in the order of the run index
    phi_gaussian, phi_soliton  (n,) single-particle profiles centred at 0
                               (phi_soliton is NaN if not computed)
    soliton_omega, soliton_residual, soliton_points_per_width
                               eigenvalue, eigen-residual and resolution
                               of the stationary profile (NaN if absent)
    params       (P, 2)        command-line parameters as (name, value) strings
    provenance   (Q, 2)        date, command line and library versions

Wavefunction snapshots at t = 0, tmax/4, ..., tmax are written to
data/equal_mass_<tag>_snapshots_<profile>.npz (arrays t_snap (5,), x (n,),
psi_snap (4, 5, n, n) complex64 with first index particle 1 and second index
particle 2, and the labels state, mu1, mu2 of the four runs; fewer runs for
a subset).

The same stem also gets two CSV tables written by sn2b_io.py (columns
documented there): <stem>_timeseries.csv, one row per run and time, and
<stem>_summary.csv, one row per run.

A summary table (entropy, conservation, box diagnostics) is printed.

ALGORITHM
---------
1. Build the grid; the stationary profile by sn2b.sn_ground_state (imaginary
   time, then SCF) at mass 1 and the given kappa, eps; the Gaussian by
   sn2b.gaussian. Print the eigen-residual before and after the off-grid
   translation by r0/2 and the resolution of the profile.
2. Build the selected initial states with sn2b.initial_states and stack
   them into one batch with mu1 = mu2 = 1.
3. Evolve the batch with sn2b.run_batch (Strang splitting, observables every
   --record-dt, five snapshots).
4. Save the .npz file, the snapshot files and the two CSV tables; print the
   summary.

WORKFLOW
--------
Called by reproduce_all.sh (steps 1-3) and test_pipeline.sh. The output is
read by plot_dynamics.py, plot_snapshots.py, plot_checks.py and
report_numbers.py.

REQUIREMENTS
------------
sn2b.py and sn2b_io.py in the same directory, jax, numpy, pandas.
"""

import argparse
import os
import sys
import time

import numpy as np

import sn2b
import sn2b_io
from sn2b import jnp

PROFILES = ("gaussian", "soliton")


def parse_arguments():
    """Command-line options of the driver; see --help for the list.

    Returns the argparse Namespace. Every option except --overwrite is
    stored in the output as `params` (name, value string pairs), which
    sn2b_io and the plotting scripts use to identify and compare runs.
    Defaults: n = 512, L = 80, dt = 0.01, tmax = 40, record-dt = 0.1,
    eps = 0.2, kappa = gamma = 1, r0 = 6, sigma0 = 1.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=512, help="grid points per particle")
    ap.add_argument("--length", type=float, default=80.0, help="box length L")
    ap.add_argument("--dt", type=float, default=0.01, help="time step")
    ap.add_argument("--tmax", type=float, default=40.0, help="final time")
    ap.add_argument("--record-dt", type=float, default=0.1, help="spacing of recorded observables")
    ap.add_argument("--eps", type=float, default=0.2, help="softening length")
    ap.add_argument("--kappa", type=float, default=1.0, help="self-gravity coupling")
    ap.add_argument("--gamma", type=float, default=1.0, help="pair coupling")
    ap.add_argument("--r0", type=float, default=6.0, help="initial separation")
    ap.add_argument("--sigma0", type=float, default=1.0, help="Gaussian width / seed width")
    ap.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES),
                    help="single-particle profiles to run (default: both)")
    ap.add_argument("--states", nargs="+", choices=sn2b.STATE_NAMES, default=list(sn2b.STATE_NAMES),
                    help="initial states to run (default: all four)")
    ap.add_argument("--tag", default=None, help="output tag (default: built from the parameters)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    return ap.parse_args()


def main():
    """Run the equal-mass batch, save the data and print a summary.

    See the module header for the algorithm and the output files. Exits
    with a message if the output file exists (without --overwrite) or if a
    stationary profile is requested at kappa <= 0.
    """
    # --- options and grid ---------------------------------------------------------
    a = parse_arguments()
    # Keep the canonical order of profiles and states, whatever the order given.
    profiles = [p for p in PROFILES if p in a.profiles]
    state_names = [s for s in sn2b.STATE_NAMES if s in a.states]
    if "soliton" in profiles and a.kappa <= 0.0:
        raise SystemExit("the stationary SN profile needs kappa > 0; use --profiles gaussian for kappa = 0")
    grid = sn2b.make_grid(a.n, a.length)

    # Output name, fixed before any computation so that an existing file is
    # never replaced by accident.
    tag = a.tag or f"eps{a.eps:g}_kappa{a.kappa:g}_gamma{a.gamma:g}_n{a.n}_L{a.length:g}_dt{a.dt:g}"
    if not a.tag and (len(profiles), len(state_names)) != (len(PROFILES), len(sn2b.STATE_NAMES)):
        tag += "_" + "-".join(profiles + state_names)        # subset runs get their own file
    path = f"data/equal_mass_{tag}.npz"
    sn2b_io.refuse_overwrite(path, a.overwrite)

    # --- single-particle profiles, centred at x = 0 ---------------------------
    gauss = sn2b.gaussian(grid, 0.0, a.sigma0)
    if "soliton" in profiles:
        soliton, omega, residual = sn2b.sn_ground_state(grid, 1.0, a.kappa, a.eps, a.sigma0)
        points, nyquist = sn2b.profile_resolution(soliton, grid)
        # Residual of the profile after the off-grid translation used below.
        shifted_residual = sn2b.sn_residual(sn2b.translate(soliton, a.r0 / 2, grid), grid, 1.0, a.kappa, a.eps)[1]
        print(f"SN profile: omega = {float(omega):.6f}, eigen-residual = {float(residual):.1e} "
              f"(after translation {float(shifted_residual):.1e}), "
              f"{float(points):.1f} grid points per width, Nyquist ratio {float(nyquist):.1e}")
    else:
        # Not computed for a Gaussian-only run; stored as NaN.
        soliton, omega, residual, points = jnp.full(grid.n, jnp.nan), jnp.nan, jnp.nan, jnp.nan

    # --- batch of initial states, index b = len(states) * profile + state -----
    # Equal masses: both particles use the same centred profile.
    centred = {"gaussian": gauss, "soliton": soliton}
    psi0 = []
    for profile in profiles:
        states = sn2b.initial_states(centred[profile], centred[profile], a.r0, grid)
        psi0 += [states[name] for name in state_names]
    psi0 = jnp.stack(psi0)
    ones = jnp.ones(psi0.shape[0])
    # One Phys of (B,) arrays: the form expected by jax.vmap in run_batch.
    phys = sn2b.Phys(ones, ones, a.kappa * ones, a.gamma * ones, a.eps * ones)

    # --- evolution --------------------------------------------------------------
    t0 = time.time()
    out = sn2b.run_batch(grid, psi0, phys, a.dt, a.tmax, record_dt=a.record_dt)
    print(f"evolved {psi0.shape[0]} runs to t = {a.tmax} in {time.time() - t0:.0f} s")

    # --- save -------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)
    # All options as sorted (name, value) strings; --overwrite is left out so
    # that a rerun with --overwrite has the same params as the original.
    params = np.array(sorted((k, str(v)) for k, v in vars(a).items() if k != "overwrite"), dtype=str)
    # Wavefunction snapshots go to separate files, one per profile.
    labels = [(p, s, 1.0, 1.0) for p in profiles for s in state_names]
    sn2b_io.save_snapshots(path[:-4], out.pop("psi_snap"), out.pop("t_snap"), np.asarray(grid.x), labels, params)
    np.savez_compressed(
        path, **out, x=np.asarray(grid.x), profiles=np.array(profiles),
        states=np.array(state_names), phi_gaussian=np.asarray(gauss),
        phi_soliton=np.asarray(soliton), soliton_omega=float(omega),
        soliton_residual=float(residual), soliton_points_per_width=float(points),
        params=params, provenance=sn2b_io.provenance(sys.argv))
    print("saved", path)
    # Self-describing tables: <stem>_timeseries.csv and <stem>_summary.csv.
    sn2b_io.save_frames(path)

    # --- summary ----------------------------------------------------------------
    # Conservation over all runs: norm error and energy drift relative to t = 0.
    e = out["energy"]
    print(f"max |norm - 1| = {np.max(np.abs(out['norm'] - 1)):.1e}, "
          f"max relative energy drift = {np.max(np.abs(e - e[:, :1]) / np.abs(e[:, :1])):.1e}")
    # One line per run: entropy at t = 0, its maximum and final value, and
    # the box diagnostics at mid-run and at the end.
    half = len(out["t"]) // 2
    print(f"{'profile':9s}{'state':16s}{'S(0)':>8s}{'max S':>8s}{'S(end)':>8s}"
          f"{'p_edge(t/2)':>13s}{'p_edge(end)':>13s}{'p_wrap(end)':>13s}")
    for b in range(psi0.shape[0]):
        s = out["svn"][b]
        print(f"{profiles[b // len(state_names)]:9s}{state_names[b % len(state_names)]:16s}{s[0]:8.3f}{s.max():8.3f}{s[-1]:8.3f}"
              f"{out['p_edge'][b, half]:13.1e}{out['p_edge'][b, -1]:13.1e}{out['p_wrap'][b, -1]:13.1e}")


if __name__ == "__main__":
    main()
