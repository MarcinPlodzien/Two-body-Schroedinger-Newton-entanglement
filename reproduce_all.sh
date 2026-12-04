#!/usr/bin/env bash
# reproduce_all.sh -- generate every data file, table and figure of the paper,
# in the correct order.
#
# PURPOSE
#   One command from the bare code to all results. The repository contains no
#   data: this script creates data/ and figures/. Each step is a plain call of
#   one script, in the order in which the results appear in the paper.
#
# USAGE
#   bash reproduce_all.sh            # everything
#   bash reproduce_all.sh tests      # only the checks (about three minutes)
#   bash reproduce_all.sh figures    # only redraw figures and numbers from existing data
#
# STEPS
#   0  checks of the library (test_sn2b.py) and of the workflow (test_pipeline.sh)
#   1  equal masses, baseline: kappa = gamma = 1, eps = 0.2          -> main figures
#   2  checks: eps = 0.5; gamma = 0; time step halved                 -> appendix, methods
#   3  self-coupling scan of the localized product on the fine grid   -> appendix
#   4  mass-ratio scans on the fine grid, both profiles               -> mass figures
#   5  all figures
#   6  every number quoted in the text                                -> data/numbers.txt
#
# OUTPUT
#   data/*.npz                 arrays (observables, single-particle profiles)
#   data/*_snapshots_*.npz     wavefunction snapshots
#   data/*_timeseries.csv      one row per run and recorded time
#   data/*_summary.csv         one row per run
#   figures/*.pdf              figures
#   data/numbers.txt           every number quoted in the text
#
# COST
#   Steps 1 and 2 use 512 grid points per particle and dt = 0.01. Step 3 uses
#   1024 points and dt = 0.0025, step 4 uses 1024 points and dt = 0.01.
#   On a 16-core CPU the whole script takes several hours; steps 3 and 4
#   dominate. The steps are independent after step 0 and can be run on
#   separate machines by copying the corresponding lines.
#
# REQUIREMENTS
#   pip install -r requirements.txt
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-all}"

# ---- numerical settings -----------------------------------------------------
BOX="--length 80 --tmax 40 --record-dt 0.2"
STD="--n 512  --dt 0.01   $BOX"          # standard grid
# Fine grid for narrow stationary profiles. It resolves the core of the kernel,
# and the time step has to be reduced with it: at dt = 0.01 the Gaussian runs
# of the self-coupling scan are not converged at late times.
FINE="--n 1024 --dt 0.0025 $BOX"
T512="n512_L80_dt0.01"
T1024="n1024_L80_dt0.0025"
KAPPAS="1 1.5 2.5 4 6"                   # self-couplings of the scan (gamma = 1)

# ---- data files ---------------------------------------------------------------
BASE="data/equal_mass_eps0.2_kappa1_gamma1_${T512}.npz"
EPS5="data/equal_mass_eps0.5_kappa1_gamma1_${T512}.npz"
GAM0="data/equal_mass_eps0.2_kappa1_gamma0_${T512}.npz"
HALF="data/equal_mass_eps0.2_kappa1_gamma1_n512_L80_dt0.005.npz"
MASS_G="data/mass_scan_gaussian_eps0.5_kappa1_gamma1_n1024_L80_dt0.01.npz"
MASS_S="data/mass_scan_soliton_eps0.5_kappa1_gamma1_n1024_L80_dt0.01.npz"
kappa_file() { echo "data/equal_mass_eps0.2_kappa$1_gamma1_${T1024}_gaussian-soliton-product.npz"; }

if [ "$MODE" != "figures" ]; then
  echo "== 0. checks of the library and of the workflow"
  python test_sn2b.py
  bash test_pipeline.sh
  [ "$MODE" = "tests" ] && exit 0

  echo "== 1. equal masses, baseline (kappa = gamma = 1, eps = 0.2)"
  python run_equal_mass.py $STD

  echo "== 2. checks: softening length, pair coupling off, time step halved"
  python run_equal_mass.py $STD --eps 0.5
  python run_equal_mass.py $STD --gamma 0
  python run_equal_mass.py --n 512 --length 80 --dt 0.005 --tmax 40 --record-dt 0.2

  echo "== 3. self-coupling scan of the localized product (fine grid)"
  for k in $KAPPAS; do
    python run_equal_mass.py $FINE --kappa "$k" --states product
  done

  echo "== 4. mass-ratio scans (eps = 0.5, ratios 1 to 4, fine grid)"
  # eps = 0.5 gives a smooth kernel: the standard time step is converged here
  # (the entropies agree with the 512-point scan to better than 1e-6).
  MASS="--eps 0.5 --ratio-max 4 --n-ratios 13 --snapshot-ratios 1 2 3 4 --n 1024 --dt 0.01 $BOX"
  python run_mass_scan.py --profile gaussian $MASS
  python run_mass_scan.py --profile soliton  $MASS
fi

echo "== 5. figures"
python plot_snapshots.py "$BASE"                       # equal-mass snapshot figures
python plot_dynamics.py  "$BASE"                       # entropy and Schmidt spectrum
python plot_snapshots.py "$MASS_S" --ratios 3          # mass-asymmetric collision
python plot_mass_asymmetry.py "$MASS_G" "$MASS_S"      # participation ratio and entropy vs mass ratio
KAPPA_FILES=""; for k in $KAPPAS; do KAPPA_FILES="$KAPPA_FILES $(kappa_file "$k")"; done
python plot_checks.py "$BASE" "$EPS5" "$GAM0" --kappa-scan $KAPPA_FILES   # appendix figure

echo "== 6. numbers quoted in the text"
{
  python report_numbers.py "$BASE" --wigner
  python report_numbers.py "$BASE" --tmax 20
  python report_numbers.py "$BASE" "$HALF"             # time-step convergence
  python report_numbers.py "$EPS5" --wigner
  python report_numbers.py "$GAM0"
  python report_numbers.py $KAPPA_FILES
  python report_numbers.py "$MASS_G" "$MASS_S"
} 2>/dev/null | tee data/numbers.txt
echo "done"
