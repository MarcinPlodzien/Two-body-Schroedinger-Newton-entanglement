# From the paper to the code

Where each equation, quantity and figure of the paper lives in this package.
Function names refer to `sn2b.py` unless another file is given.

## Equations

| paper | code |
|---|---|
| two-body equation of motion, self-potentials, pair potential | `make_evolver` (functions `potential`, `kinetic`), `kernel_hat`, `convolve`, `pair_kernel` |
| softened kernel U_ε | `soft_kernel` |
| marginal densities ρ₁, ρ₂ | `marginals` |
| conserved energy functional | `observables` (`e_kin`, `e_pair`, `e_self`, `energy`) |
| Schmidt decomposition, von Neumann entropy, purity | `schmidt_spectrum`, `entropy`, `observables` (`svn`, `purity`, `schmidt`) |
| relative-coordinate Wigner function, equal and unequal masses | `relative_wigner`, `wigner_momentum_grid` |
| separations Δx_mean and D_rel | `observables` (`x1`, `x2`, `d_rel`); `dx_mean` in `sn2b_io.timeseries_frame` |
| short-time growth of the linear entropy, coefficient 2⟨V_res²⟩ | `short_time_coefficient` |
| stationary single-particle SN profile | `sn_ground_state`, `sn_residual`, `profile_resolution` |
| Gaussian wavepacket, translated components φ_L, φ_R | `gaussian`, `translate` |
| initial states Ψ_I … Ψ_IV | `initial_states` |
| participation ratio | `observables` (`pr1`, `pr2`) |

## Numerical method

| statement | code |
|---|---|
| Strang split-step Fourier propagation | `make_evolver` |
| periodic grid, minimum-image distances | `make_grid`, `minimum_image` |
| quadrature weight of every convolution | `kernel_hat` |
| box diagnostics | `observables` (`p_edge`, `p_wrap`) |
| batches of runs | `run_batch` (uses `jax.vmap`) |

## Figures

| figure | data from | drawn by |
|---|---|---|
| snapshots of the localized product, Gaussian and stationary profiles | `run_equal_mass.py` | `plot_snapshots.py` |
| snapshots of the delocalized product, correlated and anticorrelated states | `run_equal_mass.py` | `plot_snapshots.py` |
| entropy and Schmidt spectrum versus time | `run_equal_mass.py` | `plot_dynamics.py` |
| snapshots of a mass-asymmetric collision | `run_mass_scan.py --profile soliton` | `plot_snapshots.py` |
| participation ratio and entropy versus mass ratio | `run_mass_scan.py`, both profiles | `plot_mass_asymmetry.py` |
| softening length, pair-coupling control and self-coupling scan (appendix) | `run_equal_mass.py --eps 0.5`, `--gamma 0`, `--kappa <value> --states product --n 1024 --dt 0.0025` | `plot_checks.py` |

## Numbers quoted in the text

All of them are printed by `report_numbers.py` from the saved data;
`reproduce_all.sh` collects the output in `data/numbers.txt`.

## Checks

| what | where |
|---|---|
| library against a dense numpy reference, analytic results, exact properties | `test_sn2b.py` |
| all scripts working together on a tiny grid | `test_pipeline.sh` |
