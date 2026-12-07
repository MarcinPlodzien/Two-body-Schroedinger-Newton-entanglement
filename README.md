# Two-body Schrödinger–Newton model: entanglement generation

Code for

> M. Płodzień, J. Osęka-Lenart, M. Lewenstein, M. Eckstein,
> *Entanglement generation in a two-body Schrödinger–Newton model*,
> [arXiv:2605.06577](https://arxiv.org/abs/2605.06577).

## Model

Two distinguishable particles in one dimension, wavefunction Ψ(x₁, x₂, t), ħ = 1:

```
i ∂Ψ/∂t = [ −∂²/∂x₁²/(2μ₁) − ∂²/∂x₂²/(2μ₂)
            − κ μ₁² (U_ε ∗ ρ₁)(x₁) − κ μ₂² (U_ε ∗ ρ₂)(x₂)
            − γ μ₁ μ₂ U_ε(x₁ − x₂) ] Ψ ,        U_ε(r) = 1/√(r² + ε²)
```

ρ₁, ρ₂ are the marginal densities of |Ψ|². The κ terms are the nonlinear
self-gravity of each particle and act on one particle at a time, so they leave
the Schmidt spectrum unchanged. The γ term is the linear, nonseparable pair
potential and is the only source of entanglement.

## Method

- Periodic grid, n points per particle, Ψ stored as an n × n complex array.
- Second-order Strang split-step Fourier propagation. The nonlinear potential
  substep is exact because a phase multiplication does not change the density.
- All convolutions and integrals carry the quadrature weight dx.
- Stationary single-particle SN profiles: imaginary time followed by a
  self-consistent-field iteration with the dense Hamiltonian.
- Entanglement from the singular values of Ψ; relative-coordinate Wigner
  function on the grid, with Fourier interpolation for the off-grid shifts that
  occur for unequal masses.
- JAX, double precision, CPU. One jit-compiled propagator; `jax.vmap` runs a
  batch of initial states or parameters in a single call.

## Files

| file | purpose |
|---|---|
| `sn2b.py` | library: grid, kernel, profiles, initial states, propagator, observables, Wigner function |
| `test_sn2b.py` | checks against a dense numpy reference, analytic results and exact properties of the model |
| `run_equal_mass.py` | four initial states × two profiles at equal masses |
| `run_mass_scan.py` | localized-product collision versus mass ratio |
| `plot_dynamics.py` | entropy and Schmidt spectrum versus time |
| `plot_snapshots.py` | joint density, marginals and relative Wigner function |
| `plot_mass_asymmetry.py` | participation ratio and entropy versus time and mass ratio |
| `plot_checks.py` | entropy for two softening lengths, with the pair potential switched off, and peak entropy versus self-coupling |
| `report_numbers.py` | prints every number quoted in the text from the saved data |
| `plotstyle.py` | shared figure style |
| `sn2b_io.py` | data records: tidy pandas tables of every run, provenance |
| `reproduce_all.sh` | one command from an empty `data/` directory to all figures and numbers |
| `requirements.txt` | library versions used for the paper |
| `test_pipeline.sh` | end-to-end test of all scripts on a tiny grid |
| `PAPER_TO_CODE.md` | where each equation and figure of the paper lives in the code |
| `CITATION.cff`, `LICENSE` | how to cite; MIT licence |

Every file opens with a header stating its purpose, usage, inputs and outputs
(array names and shapes of the data files included).

## Reproducing the results

The repository contains the code only. One script runs everything in the
correct order and creates `data/` and `figures/`:

```bash
pip install -r requirements.txt
bash reproduce_all.sh            # checks, all simulations, all figures, numbers.txt
bash reproduce_all.sh tests      # only the checks
bash reproduce_all.sh figures    # redraw figures and numbers from existing data
```

The steps are listed in the header of `reproduce_all.sh`. Single steps by hand:

```bash
python run_equal_mass.py                               # baseline -> data/equal_mass_<tag>.npz
python plot_dynamics.py  data/equal_mass_<tag>.npz
python plot_snapshots.py data/equal_mass_<tag>.npz
python report_numbers.py data/equal_mass_<tag>.npz

python run_mass_scan.py --profile soliton --eps 0.5 --n 1024 --n-ratios 13 --snapshot-ratios 1 2 3 4    # paper settings -> data/mass_scan_soliton_<tag>.npz
python run_equal_mass.py --kappa 4 --states product --n 1024 --dt 0.0025    # one point of the self-coupling scan
```

Every driver takes `--eps`, `--kappa`, `--gamma`, `--n`, `--length`, `--dt`,
`--tmax` (see `--help`). The paper records observables every 0.2 time units
(`--record-dt 0.2`); the exact command line of every run used in the paper is
in `reproduce_all.sh`.

## Run time

The code runs on the CPU. Measured on an 8-core Intel i9-10885H laptop
(16 threads): the equal-mass run on the n = 256, L = 40 grid takes about
2 minutes; a four-ratio mass scan on the n = 1024 grid with dt = 0.005 about
20 minutes; the longest run of the paper (self-coupling 4, n = 1024,
dt = 0.00125, two profiles) about 2 hours. The complete `reproduce_all.sh`
takes many hours, and `bash reproduce_all.sh tests` a few minutes.

## Numerical checks

`reproduce_all.sh` repeats the calculations with the time step halved (and
quartered at the largest self-couplings), with the number of grid points
doubled, and with a larger box, and `report_numbers.py` prints the resulting
differences of the entropy into `data/numbers.txt`. These are the checks
quoted in the paper.

## Data records

Each run of a driver writes three files with a common stem, plus one snapshot file per profile:

| file | content |
|---|---|
| `<stem>_snapshots_<profile>.npz` | wavefunction snapshots |
| `<stem>.npz` | arrays: observables, single-particle profiles, grid, parameters, provenance (date, command line, library versions) |
| `<stem>_timeseries.csv` | pandas table, one row per run and recorded time: run labels, time, entropy, Schmidt eigenvalues, positions, widths, energies, box diagnostics, and all parameters |
| `<stem>_summary.csv` | pandas table, one row per run: initial, peak, late-time and final entropy, conservation errors, box diagnostics, parameters |

The column definitions are in the header of `sn2b_io.py`. Example:

```python
import pandas as pd
ts = pd.read_csv("data/equal_mass_<tag>_timeseries.csv")
ts[(ts.profile == "soliton") & (ts.state == "product")].plot(x="t", y="svn")
```

`bash reproduce_all.sh` generates all of these, and the file `data/numbers.txt`
with every number quoted in the text.

## Reliability diagnostics

Each run records the probability in the outer fifth of the periodic box
(`p_edge`) and the probability with |x₁ − x₂| > L/2 (`p_wrap`). Results are
reliable only while both are negligible. For stationary profiles the drivers
print the number of grid points per profile width and the eigen-equation
residual after translation; an under-resolved profile is not a stationary
state on the grid.

Tested with Python 3.13, JAX 0.11, NumPy 2.1, Matplotlib 3.10, and with
Python 3.14, JAX 0.12.1, which give the same results.
