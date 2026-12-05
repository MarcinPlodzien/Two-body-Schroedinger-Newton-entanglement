"""
run_mass_scan.py -- localized-product collision as a function of mass ratio.

PURPOSE
-------
Produces the data behind the mass-asymmetry figure and the snapshot figure of
a mass-asymmetric collision.

WHAT IS COMPUTED
----------------
Particle 2 has mass mu2 = 1. The mass mu1 of particle 1 is scanned from
--ratio-min to --ratio-max. The initial state is the localized product

    Psi_I(x1, x2) = phi_1(x1 + r0/2) phi_2(x2 - r0/2),

particle 1 (heavy) on the left, particle 2 (light) on the right. The
single-particle profiles are

    --profile gaussian : both Gaussians of width sigma0
    --profile soliton  : stationary SN profiles, phi_1 for mass mu1 and
                         phi_2 for mass 1, at the given kappa and eps

All mass ratios advance together as one vmapped batch. The model and the
method are described in sn2b.py.

RESOLUTION
----------
The stationary profile narrows with the mass. The script prints, for the
heaviest particle, the number of grid points per profile width and the
eigen-residual after the off-grid translation. A profile with fewer than
about five points per width, or with a translated residual that is not
small, is under-resolved: use a finer grid or a smaller --ratio-max.

USAGE
-----
    python run_mass_scan.py --profile gaussian
    python run_mass_scan.py --profile soliton
    python run_mass_scan.py --profile soliton --ratio-max 3 --n-ratios 9 --n 1024
    python run_mass_scan.py --help

OUTPUT
------
data/mass_scan_<profile>_<tag>.npz. Arrays, with M mass ratios, R recorded
times, n grid points:

    mu1          (M,)          mass ratios mu1/mu2
    t            (R,)          recorded times, spacing --record-dt
    svn, purity, x1, x2, d_rel, d_rel_ring, pr1, pr2, norm, e_kin, e_pair,
    e_self, energy, p_edge, p_wrap
                 (M, R)        observables, defined in sn2b.observables;
                               pr2 is the participation ratio of the light particle
    schmidt      (M, R, 6)     six largest Schmidt eigenvalues
    x            (n,)          grid
    phi1         (M, n)        profile of particle 1 for each mass, centred at 0
    phi2         (n,)          profile of particle 2
    points_per_width, translated_residual
                 (M,)          resolution diagnostics of phi1 (see above);
                               for Gaussians the residual is NaN and the
                               width is that of the common Gaussian
    params       (P, 2)        command-line parameters as (name, value) strings
    provenance   (Q, 2)        date, command line and library versions

Wavefunction snapshots at t = 0, tmax/4, ..., tmax for the mass ratios of
--snapshot-ratios are written to data/mass_scan_<profile>_<tag>_snapshots_<profile>.npz
(arrays t_snap (5,), x (n,), psi_snap (K, 5, n, n) complex64, labels state, mu1, mu2).

The same stem also gets two CSV tables written by sn2b_io.py (columns
documented there): <stem>_timeseries.csv, one row per run and time, and
<stem>_summary.csv, one row per run.

ALGORITHM
---------
1. Mass ratios mu1 = linspace(ratio-min, ratio-max, n-ratios), mu2 = 1.
2. Profiles: for Gaussians the same Gaussian for every mass (the width does
   not depend on the mass); for stationary profiles sn2b.sn_ground_state
   vmapped over mu1 and jit-compiled, plus one call at mass 1 for phi_2.
3. Initial states Psi_I for every mass ratio (vmapped
   sn2b.initial_states), evolved together by sn2b.run_batch.
4. Snapshots are kept for the stored mass ratios nearest to
   --snapshot-ratios; arrays, snapshots and CSV tables are saved.

WORKFLOW
--------
Called by reproduce_all.sh (step 4) and test_pipeline.sh. The output is
read by plot_mass_asymmetry.py, plot_snapshots.py and report_numbers.py.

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
from sn2b import jax, jnp


def parse_arguments():
    """Command-line options of the mass scan; see --help for the list.

    Returns the argparse Namespace. Every option except --overwrite is
    stored in the output as `params`. Defaults: ratios 1 to 4 in 31 steps,
    snapshots at ratios 1, 2, 4, n = 512, L = 80, dt = 0.01, tmax = 40,
    record-dt = 0.2, eps = 0.2, kappa = gamma = 1, r0 = 6, sigma0 = 1.
    --profile has no default.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=("gaussian", "soliton"), required=True)
    ap.add_argument("--ratio-min", type=float, default=1.0, help="smallest mu1/mu2 (>= 1)")
    ap.add_argument("--ratio-max", type=float, default=4.0, help="largest mu1/mu2")
    ap.add_argument("--n-ratios", type=int, default=31, help="number of mass ratios")
    ap.add_argument("--snapshot-ratios", type=float, nargs="*", default=[1.0, 2.0, 4.0],
                    help="mass ratios for which wavefunction snapshots are stored")
    ap.add_argument("--n", type=int, default=512, help="grid points per particle")
    ap.add_argument("--length", type=float, default=80.0, help="box length L")
    ap.add_argument("--dt", type=float, default=0.01, help="time step")
    ap.add_argument("--tmax", type=float, default=40.0, help="final time")
    ap.add_argument("--record-dt", type=float, default=0.2, help="spacing of recorded observables")
    ap.add_argument("--eps", type=float, default=0.2, help="softening length")
    ap.add_argument("--kappa", type=float, default=1.0, help="self-gravity coupling")
    ap.add_argument("--gamma", type=float, default=1.0, help="pair coupling")
    ap.add_argument("--r0", type=float, default=6.0, help="initial separation")
    ap.add_argument("--sigma0", type=float, default=1.0, help="Gaussian width / seed width")
    ap.add_argument("--tag", default=None, help="output tag (default: built from the parameters)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    return ap.parse_args()


def main():
    """Run the mass scan, save the data and print a summary.

    See the module header for the algorithm and the output files. Exits
    with a message if the ratios are not 1 <= ratio-min <= ratio-max (the
    light particle must be particle 2) or if the output file exists.
    """
    # --- options, grid, output name, mass ratios ----------------------------------
    a = parse_arguments()
    if not 1.0 <= a.ratio_min <= a.ratio_max:
        raise SystemExit("need 1 <= ratio-min <= ratio-max: particle 2 is the light particle (pr2 is its width)")
    grid = sn2b.make_grid(a.n, a.length)
    # Output name, fixed before any computation so that an existing file is
    # never replaced by accident.
    tag = a.tag or f"eps{a.eps:g}_kappa{a.kappa:g}_gamma{a.gamma:g}_n{a.n}_L{a.length:g}_dt{a.dt:g}"
    path = f"data/mass_scan_{a.profile}_{tag}.npz"
    sn2b_io.refuse_overwrite(path, a.overwrite)
    mu1 = jnp.linspace(a.ratio_min, a.ratio_max, a.n_ratios)
    ones = jnp.ones_like(mu1)

    # --- single-particle profiles: phi1[b] at mass mu1[b], phi2 at mass 1 -----
    if a.profile == "gaussian":
        phi2 = sn2b.gaussian(grid, 0.0, a.sigma0)
        phi1 = jnp.tile(phi2, (a.n_ratios, 1))
        points = np.full(a.n_ratios, float(sn2b.profile_resolution(phi2, grid)[0]))
        translated_residual = np.full(a.n_ratios, np.nan)       # not a stationary state
    else:
        # Stationary profile for every mu1 in one compiled, vmapped call.
        ground = jax.jit(jax.vmap(lambda mu: sn2b.sn_ground_state(grid, mu, a.kappa, a.eps, a.sigma0)))
        phi1, _, residual = ground(mu1)
        phi2 = sn2b.sn_ground_state(grid, 1.0, a.kappa, a.eps, a.sigma0)[0]
        points = np.asarray(jax.vmap(lambda p: sn2b.profile_resolution(p, grid)[0])(phi1))
        # Residual after the translation by -r0/2 that `initial_states` applies.
        translated_residual = np.asarray(jax.vmap(
            lambda p, mu: sn2b.sn_residual(sn2b.translate(p, -a.r0 / 2, grid), grid, mu, a.kappa, a.eps)[1])(phi1, mu1))
        print(f"SN profiles: max eigen-residual {float(jnp.max(residual)):.1e} before translation")
        for b in range(0, a.n_ratios, max(1, a.n_ratios // 6)):
            print(f"  mu1/mu2 = {float(mu1[b]):.2f}: {points[b]:5.1f} grid points per width, "
                  f"residual after translation {translated_residual[b]:.1e}")

    # --- localized product for every mass ratio; Phys of (M,) arrays ---------
    psi0 = jax.vmap(lambda p1: sn2b.initial_states(p1, phi2, a.r0, grid)["product"])(phi1)
    phys = sn2b.Phys(mu1, ones, a.kappa * ones, a.gamma * ones, a.eps * ones)

    # --- evolution --------------------------------------------------------------
    t0 = time.time()
    out = sn2b.run_batch(grid, psi0, phys, a.dt, a.tmax, record_dt=a.record_dt)
    print(f"evolved {a.n_ratios} mass ratios to t = {a.tmax} in {time.time() - t0:.0f} s")

    # Keep wavefunction snapshots only for the requested ratios (nearest grid value).
    # Requests that map to the same stored ratio give one entry (set).
    keep = sorted({int(np.argmin(np.abs(np.asarray(mu1) - r))) for r in a.snapshot_ratios})
    psi_snap, t_snap = out.pop("psi_snap")[keep], out.pop("t_snap")
    snapshot_labels = [(a.profile, "product", float(mu1[i]), 1.0) for i in keep]

    # --- save -------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)
    # All options as sorted (name, value) strings, --overwrite left out.
    params = np.array(sorted((k, str(v)) for k, v in vars(a).items() if k != "overwrite"), dtype=str)
    sn2b_io.save_snapshots(path[:-4], psi_snap, t_snap, np.asarray(grid.x), snapshot_labels, params)
    np.savez_compressed(path, **out, x=np.asarray(grid.x), mu1=np.asarray(mu1),
                        phi1=np.asarray(phi1), phi2=np.asarray(phi2),
                        points_per_width=points, translated_residual=translated_residual,
                        params=params, provenance=sn2b_io.provenance(sys.argv))
    print("saved", path)
    # Self-describing tables: <stem>_timeseries.csv and <stem>_summary.csv.
    sn2b_io.save_frames(path)

    # --- summary ----------------------------------------------------------------
    # Conservation and box diagnostics over all runs, then about six ratios.
    e = out["energy"]
    print(f"max |norm - 1| = {np.max(np.abs(out['norm'] - 1)):.1e}, "
          f"max relative energy drift = {np.max(np.abs(e - e[:, :1]) / np.abs(e[:, :1])):.1e}, "
          f"max p_edge = {out['p_edge'].max():.1e}")
    for b in range(0, a.n_ratios, max(1, a.n_ratios // 6)):
        print(f"  mu1/mu2 = {float(mu1[b]):.2f}: max S_vN = {out['svn'][b].max():.3f}, "
              f"max PR(light) = {out['pr2'][b].max():.2f}, p_edge(end) = {out['p_edge'][b, -1]:.1e}")


if __name__ == "__main__":
    main()
