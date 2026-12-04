#!/usr/bin/env bash
# test_pipeline.sh -- end-to-end test of the whole workflow on a tiny grid.
#
# PURPOSE
#   Runs every driver, the table export, every plotting script and the numbers
#   report once, with a grid and a time window small enough to finish in about
#   two minutes. It checks that the scripts work together and that every
#   expected output file is written. It does not check physics; that is the
#   job of test_sn2b.py.
#
# USAGE
#   bash test_pipeline.sh
#
# OUTPUT
#   Everything is written to a temporary directory, which is removed at the
#   end. The data/ and figures/ directories of the package are not touched.
#   Exit status 0 and the line "PIPELINE OK" on success.
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp "$SRC"/*.py "$WORK"/
cd "$WORK"

SMALL="--n 64 --length 40 --dt 0.02 --tmax 4 --record-dt 0.5"
TAG="n64_L40_dt0.02"

python run_equal_mass.py $SMALL --eps 0.5                          2>/dev/null
python run_equal_mass.py $SMALL --eps 1.0                          2>/dev/null
python run_equal_mass.py $SMALL --eps 0.5 --kappa 2                2>/dev/null
python run_equal_mass.py $SMALL --eps 0.5 --gamma 0                2>/dev/null
python run_mass_scan.py --profile gaussian $SMALL --eps 0.5 --ratio-max 2 --n-ratios 3 --snapshot-ratios 1 2 2>/dev/null
python run_mass_scan.py --profile soliton  $SMALL --eps 0.5 --ratio-max 2 --n-ratios 3 --snapshot-ratios 1 2 2>/dev/null

BASE="data/equal_mass_eps0.5_kappa1_gamma1_${TAG}.npz"
MG="data/mass_scan_gaussian_eps0.5_kappa1_gamma1_${TAG}.npz"
MS="data/mass_scan_soliton_eps0.5_kappa1_gamma1_${TAG}.npz"

python plot_dynamics.py "$BASE"                                    2>/dev/null
python plot_snapshots.py "$BASE" --x-window 15                     2>/dev/null
python plot_snapshots.py "$MS" --x-window 15                       2>/dev/null
python plot_mass_asymmetry.py "$MG" "$MS"                          2>/dev/null
# three points of a self-coupling scan of the localized product (kappa = 1, 2, 4)
for k in 1 2 4; do python run_equal_mass.py $SMALL --eps 0.5 --kappa $k --states product 2>/dev/null; done
python plot_checks.py "$BASE" "data/equal_mass_eps1_kappa1_gamma1_${TAG}.npz" "data/equal_mass_eps0.5_kappa1_gamma0_${TAG}.npz" \
       --kappa-scan data/equal_mass_eps0.5_kappa*_gamma1_${TAG}_gaussian-soliton-product.npz 2>/dev/null >/dev/null
# the comparison scripts must refuse inconsistent input
! python plot_mass_asymmetry.py "$MG" "$MG" 2>/dev/null >/dev/null || { echo "plot_mass_asymmetry accepted two Gaussian files"; exit 1; }
! python run_equal_mass.py $SMALL --eps 0.5 2>/dev/null >/dev/null || { echo "driver overwrote an existing file"; exit 1; }
python report_numbers.py "$BASE" --wigner                          2>/dev/null >/dev/null
python report_numbers.py "$BASE" "data/equal_mass_eps1_kappa1_gamma1_${TAG}.npz" 2>/dev/null >/dev/null
python report_numbers.py "$MG" "$MS" --wigner                      2>/dev/null >/dev/null
python sn2b_io.py "$BASE"                                          >/dev/null

# Every expected output must exist and be non-empty.
for f in "$BASE" "${BASE%.npz}_timeseries.csv" "${BASE%.npz}_summary.csv" \
         "${BASE%.npz}_snapshots_gaussian.npz" "${BASE%.npz}_snapshots_soliton.npz" \
         "$MS" "${MS%.npz}_timeseries.csv" "${MS%.npz}_snapshots_soliton.npz" \
         figures/fig_dynamics.pdf figures/fig_mass_asymmetry.pdf figures/fig_checks.pdf \
         figures/fig_snapshots_soliton_product.pdf figures/fig_snapshots_gaussian_anticorrelated.pdf \
         figures/fig_snapshots_soliton_product_mass_ratio_2.pdf figures/fig_snapshots_soliton_product_mass_ratio_1.pdf; do
  [ -s "$f" ] || { echo "MISSING OUTPUT: $f"; exit 1; }
done
echo "PIPELINE OK ($(ls data | wc -l) data files, $(ls figures | wc -l) figures)"
