"""
sn2b.py -- two-body Schroedinger-Newton model in one dimension (JAX library).

PURPOSE
-------
Library behind every figure and every number of
    M. Plodzien, J. Oseka-Lenart, M. Lewenstein, M. Eckstein,
    "Entanglement generation in a two-body Schroedinger-Newton model",
    arXiv:2605.06577.
It contains the grid, the interaction kernel, the single-particle profiles,
the four two-body initial states, the real-time propagator, all observables
and the relative-coordinate Wigner function. The driver scripts (run_*.py)
only choose parameters, call this library and save the result.

PHYSICS
-------
Two distinguishable particles with masses mu1, mu2 and wavefunction
Psi(x1, x2, t), normalised as  int |Psi|^2 dx1 dx2 = 1,  obey (hbar = 1,
dimensionless units, Eq. (pair_SN) of the paper)

    i dPsi/dt = [ -1/(2 mu1) d^2/dx1^2 - 1/(2 mu2) d^2/dx2^2
                  - kappa mu1^2 (U_eps * rho1)(x1)
                  - kappa mu2^2 (U_eps * rho2)(x2)
                  - gamma mu1 mu2 U_eps(x1 - x2) ] Psi ,

with the softened inverse-distance kernel  U_eps(r) = 1/sqrt(r^2 + eps^2),
the marginal densities

    rho1(x1) = int |Psi|^2 dx2 ,     rho2(x2) = int |Psi|^2 dx1 ,

and the convolution  (U_eps * rho)(x) = int U_eps(x - y) rho(y) dy.
The paper writes the self-term as  -kappa mu_i Phi_i  with
Phi_i = U_eps * (mu_i rho_i); the two factors mu_i are combined here.

    kappa : nonlinear self-gravity. Each particle feels the potential sourced
            by its own marginal density. The term acts on one particle only,
            so it cannot change the Schmidt spectrum.
    gamma : linear pair potential, the only nonseparable term and therefore
            the only source of entanglement.

METHOD
------
* Grid. Periodic, n points on [-L/2, L/2), spacing dx = L/n, the same for
  both particles. Psi is an (n, n) complex array, Psi[i, j] = Psi(x_i, x_j):
  the FIRST index is particle 1, the SECOND index is particle 2.
* Distances. Every distance entering U_eps uses the minimum-image convention
  r -> min(|r|, L - |r|), in the self-convolution and in the pair term.
* Quadrature. Integrals are Riemann sums WITH the weight: int f dx -> dx sum f.
  A convolution is  dx * sum_j U(x_i - x_j) rho_j, evaluated by FFT. The
  weight dx is stored inside the kernel (`kernel_hat`), so a convolution
  cannot be evaluated without it.
* Time stepping. Second-order Strang splitting,
      exp(-i T dt/2) exp(-i V[rho] dt) exp(-i T dt/2),
  with the kinetic factor applied exactly in Fourier space. The potential
  substep multiplies Psi by a phase, which leaves |Psi|^2 and hence V[rho]
  unchanged during the substep. The nonlinear substep is therefore integrated
  exactly and the scheme is second order. Consecutive kinetic half steps are
  merged into full steps inside a block of steps.
* Norm. The scheme is unitary. The state is never renormalised during
  real-time evolution, so the recorded norm is a genuine diagnostic.
* Box size. The recorded quantities `p_edge` and `p_wrap` measure how much
  probability has reached the edge of the periodic box. Results are reliable
  only while both are negligible.

DISCRETE EQUATIONS
------------------
Grid:  x_i = (i - n/2) dx,  i = 0..n-1,  dx = L/n;  angular wavenumbers
k_m = 2 pi fftfreq(n, dx)_m (FFT order, k = 0 first). numpy/jax FFT
conventions: fft has no prefactor, ifft carries 1/n.

Marginals (one weight dx for the integrated particle):
    rho1_i = dx sum_j |Psi_ij|^2 ,      rho2_j = dx sum_i |Psi_ij|^2 .

Potential on the (n, n) grid, V_ij = V(x_i, x_j):
    V_ij = - kappa mu1^2 C1_i - kappa mu2^2 C2_j - gamma mu1 mu2 U_eps(d_ij),
    Ca_i = dx sum_l U_eps(d_il) rhoa_l = ifft( fft(rhoa) * kernel_hat )_i ,
    kernel_hat = dx * fft( U_eps(min(l, n - l) dx) ) ,
    d_ij = min(|x_i - x_j|, L - |x_i - x_j|)        (minimum image).

Kinetic propagator, diagonal in Fourier space:
    K(tau) Psi = ifft2( exp(-i tau [k1^2/(2 mu1) + k2^2/(2 mu2)]) fft2(Psi) ).

One Strang step of size dt:
    Psi -> K(dt/2) exp(-i V[rho(K(dt/2) Psi)] dt) K(dt/2) Psi ,
where V is evaluated on the state after the first half step. Because the
middle factor is a pure phase, rho and hence V do not change across it.

Stationary single-particle profile (imaginary time, then SCF):
    omega phi = [ -1/(2 mu) d^2/dx^2 - kappa mu^2 (U_eps * |phi|^2) ] phi .

OBSERVABLES (all in `observables`)
----------------------------------
Schmidt eigenvalues lambda_k = s_k^2 dx^2 from the singular values s_k of
the matrix Psi_ij; S_vN = -sum lambda_k ln lambda_k; purity sum lambda_k^2.
Moments <x1>, <x2>, sqrt(<(x1 - x2)^2>) on the line and on the ring;
participation ratios 1/(dx sum rho_a^2); the energy functional
    E = <T1 + T2> - gamma mu1 mu2 <U_eps(x1 - x2)>
        - (kappa/2) sum_a mu_a^2 int int rho_a(x) U_eps(x - y) rho_a(y) dx dy,
conserved by the exact dynamics (the factor 1/2 is that of a Hartree
self-energy); the box diagnostics p_edge, p_wrap. Separately:
`short_time_coefficient` (C in S_L = C t^2) and `relative_wigner`.

WORKFLOW
--------
run_equal_mass.py and run_mass_scan.py build the profiles and initial
states with this library and call `run_batch`; sn2b_io.py turns the saved
arrays into tables; plot_*.py and report_numbers.py read the saved data
(plot_snapshots.py and report_numbers.py --wigner also call
`relative_wigner`); test_sn2b.py checks this library against independent
references.

PERFORMANCE
-----------
`make_evolver` returns one jit-compiled function that advances a state by a
fixed number of steps and records all scalar observables with `lax.scan`.
`jax.vmap` of that function runs a whole batch (several initial states, a
mass scan, a scan in eps or kappa) in a single compiled call; `run_batch`
wraps this and collects time series and wavefunction snapshots.

USAGE
-----
    import sn2b
    grid   = sn2b.make_grid(512, 80.0)
    phi    = sn2b.sn_ground_state(grid, mu=1.0, kappa=1.0, eps=0.2)[0]
    psi0   = sn2b.initial_states(phi, phi, r0=6.0, grid=grid)["product"]
    phys   = sn2b.Phys(mu1=1.0, mu2=1.0, kappa=1.0, gamma=1.0, eps=0.2)
    evolve = sn2b.make_evolver(grid, dt=0.01, steps_per_record=10, n_records=100)
    psi, obs = evolve(psi0, phys)          # obs["svn"][k] = S_vN at t = (k+1)*0.1

REQUIREMENTS
------------
Python >= 3.10, jax (CPU build is enough), numpy. Double precision is enabled
on import. The CPU is the default device; set the environment variable
JAX_PLATFORMS before starting Python to choose another one.
"""

import os

# Default to the CPU. `setdefault` keeps a value chosen by the caller.
# This line must precede the first `import jax`.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update("jax_enable_x64", True)   # complex128 / float64 everywhere

# Number of leading Schmidt eigenvalues stored at every recorded time.
N_SCHMIDT = 6

# A particle counts as "at the edge" when |x| > EDGE_FRACTION * L, i.e. when
# it is in the outer fifth of the box (a tenth on each side).
EDGE_FRACTION = 0.4


# =============================================================================
#  1. Grid and physical parameters
# =============================================================================
class Grid(NamedTuple):
    """Periodic one-dimensional grid shared by both particles."""

    x: jnp.ndarray   # (n,) positions  x_i = (i - n/2) dx  in [-L/2, L/2)
    k: jnp.ndarray   # (n,) angular wavenumbers, FFT ordering (k = 0 first)
    dx: float        # grid spacing L/n
    n: int           # number of points
    length: float    # box length L


class Phys(NamedTuple):
    """Physical parameters of one run.

    Every field is a scalar. A batch of runs is a `Phys` whose fields are
    arrays of equal length, which is the form `jax.vmap` expects.
    """

    mu1: float     # mass of particle 1 (first index of Psi)
    mu2: float     # mass of particle 2 (second index of Psi)
    kappa: float   # self-gravity coupling
    gamma: float   # pair-potential coupling
    eps: float     # softening length of U_eps


def make_grid(n: int, length: float) -> Grid:
    """Grid with n points on [-length/2, length/2) and its FFT wavenumbers.

    n should be even, so that x = 0 is a grid point (index n/2).

    Parameters
    ----------
    n      : number of grid points per particle.
    length : box length L (dimensionless units).

    Returns
    -------
    Grid with x_i = (i - n//2) L/n and k = 2 pi fftfreq(n, dx), i.e.
    k_m = 2 pi m / L for m = 0..n/2-1 followed by the negative wavenumbers.
    The largest |k| is the Nyquist wavenumber pi/dx (at index n/2).
    """
    dx = length / n
    x = (jnp.arange(n) - n // 2) * dx
    k = 2.0 * jnp.pi * jnp.fft.fftfreq(n, d=dx)   # angular wavenumber, FFT order
    return Grid(x=x, k=k, dx=dx, n=n, length=length)


# =============================================================================
#  2. Interaction kernel
# =============================================================================
def soft_kernel(r, eps):
    """U_eps(r) = 1/sqrt(r^2 + eps^2), elementwise.

    `r` is a distance (array of any shape), `eps` the softening length. The
    kernel is finite at r = 0, where it equals 1/eps, and approaches 1/|r|
    for |r| >> eps. Periodicity is not handled here: callers pass
    minimum-image distances.
    """
    return 1.0 / jnp.sqrt(r**2 + eps**2)


def kernel_hat(grid: Grid, eps):
    """FFT of the periodic kernel, with the quadrature weight dx included.

    The kernel is sampled as U_j = U_eps(min(j, n - j) dx), j = 0..n-1, so
    that zero separation sits at index 0 and negative separations wrap to the
    end of the array (minimum-image convention). The returned array is
    dx * FFT(U). By the convolution theorem

        (U_eps * rho)(x_i) = dx sum_j U(x_i - x_j) rho_j
                           = ifft( fft(rho) * kernel_hat )_i .

    The convolution is circular (periodic box), and the distance between
    x_i and x_j is min(|i - j|, n - |i - j|) dx, the same minimum-image
    distance used for the pair term. Returns a complex (n,) array; it is
    real up to round-off because the sampled kernel is even, U_j = U_{n-j}.
    """
    j = jnp.arange(grid.n)
    r = jnp.minimum(j, grid.n - j) * grid.dx      # periodic distance from index 0
    return grid.dx * jnp.fft.fft(soft_kernel(r, eps))


def convolve(rho, k_hat):
    """(U_eps * rho)(x) on the grid. `k_hat` must come from `kernel_hat`,
    which already carries the weight dx.

    rho   : (n,) real density (or any real function on the grid).
    k_hat : (n,) output of `kernel_hat` for the same grid and eps.
    Returns the (n,) real array dx sum_j U_eps(d_ij) rho_j. The imaginary
    part of the inverse FFT is round-off and is discarded.
    """
    return jnp.fft.ifft(jnp.fft.fft(rho) * k_hat).real


def minimum_image(d, length):
    """Periodic distance min(|d|, L - |d|) for a coordinate difference d.

    Valid for |d| <= L, which holds for any difference of two grid points
    in [-L/2, L/2). Elementwise on arrays; the result lies in [0, L/2].
    """
    d = jnp.abs(d)
    return jnp.minimum(d, length - d)


def pair_kernel(grid: Grid, eps):
    """U_eps(x1 - x2) on the (n, n) grid, minimum-image distance.
    Entry [i, j] is the kernel at x1 = x_i, x2 = x_j.

    Returns a real symmetric (n, n) array. It carries no quadrature weight:
    it multiplies Psi pointwise as a potential, and integrals over it take
    the weight dx^2 at the place of use.
    """
    d = grid.x[:, None] - grid.x[None, :]
    return soft_kernel(minimum_image(d, grid.length), eps)


# =============================================================================
#  3. Single-particle profiles
# =============================================================================
def gaussian(grid: Grid, x0, sigma0):
    """Normalised Gaussian whose DENSITY has standard deviation sigma0,

        phi(x) = (2 pi sigma0^2)^(-1/4) exp[-(x - x0)^2 / (4 sigma0^2)].

    The prefactor is fixed numerically, so that dx * sum |phi|^2 = 1 exactly.

    x0 : centre, sigma0 : width (standard deviation of |phi|^2).
    Returns an (n,) complex128 array with zero imaginary part. The Gaussian
    is not periodised: it should be narrow compared with the box.
    """
    phi = jnp.exp(-((grid.x - x0) ** 2) / (4.0 * sigma0**2))
    return (phi / jnp.sqrt(jnp.sum(phi**2) * grid.dx)).astype(jnp.complex128)


def translate(phi, shift, grid: Grid):
    """phi(x) -> phi(x - shift) by a Fourier shift.

    Exact for any real shift when phi is resolved by the grid. For a shift
    that is not a multiple of dx the result is the band-limited interpolant;
    an under-resolved profile is then distorted (see `profile_resolution`).

    Implements  phi(x - s) = ifft( fft(phi) exp(-i k s) ).  The shift is
    periodic: what leaves the box on one side re-enters on the other.
    phi : (n,) array; shift : real scalar. Returns an (n,) complex array.
    """
    return jnp.fft.ifft(jnp.fft.fft(phi) * jnp.exp(-1j * grid.k * shift))


def sn_residual(phi, grid: Grid, mu, kappa, eps):
    """How well `phi` solves the single-particle SN eigenproblem.

    With  H[phi] = -1/(2 mu) d^2/dx^2 - kappa mu^2 (U_eps * |phi|^2),
    returns

        omega    = <phi| H[phi] |phi>,
        residual = || H[phi] phi - omega phi ||   (L2 norm with weight dx).

    The residual vanishes for an exact stationary state. It is invariant
    under translation only if the translation is exact on the grid, so it is
    also the test of a translated profile.

    phi must be normalised, dx * sum |phi|^2 = 1; omega is then the
    Rayleigh quotient. The kinetic term is applied spectrally,
    -d^2/dx^2 -> k^2 in Fourier space.
    Returns (omega, residual), two real scalars.
    """
    # Self-consistent potential of phi and the action of H[phi] on phi.
    k_hat = kernel_hat(grid, eps)
    v = -kappa * mu**2 * convolve(jnp.abs(phi) ** 2, k_hat)
    h_phi = jnp.fft.ifft(grid.k**2 / (2.0 * mu) * jnp.fft.fft(phi)) + v * phi
    # Expectation value and norm of the residual vector, both with weight dx.
    omega = jnp.real(jnp.sum(jnp.conj(phi) * h_phi) * grid.dx)
    residual = jnp.sqrt(jnp.sum(jnp.abs(h_phi - omega * phi) ** 2) * grid.dx)
    return omega, residual


def profile_resolution(phi, grid: Grid):
    """Two measures of how well the grid resolves a profile.

    Returns
    -------
    points_per_width : participation ratio of the density divided by dx,
                       PR/dx with PR = 1 / int |phi|^4 dx. Roughly the number
                       of grid points across the profile.
    nyquist_ratio    : |phi_hat(k_Nyquist)| / max_k |phi_hat(k)|. A resolved
                       profile has negligible weight at the largest wavenumber.

    phi must be normalised, dx * sum |phi|^2 = 1. Both outputs are real
    scalars. For a Gaussian of density width sigma, PR = 2 sqrt(pi) sigma.
    """
    rho = jnp.abs(phi) ** 2
    points_per_width = 1.0 / (jnp.sum(rho**2) * grid.dx) / grid.dx
    # Index n/2 of the unshifted FFT is the Nyquist mode k = -pi/dx.
    phi_hat = jnp.abs(jnp.fft.fft(phi))
    return points_per_width, phi_hat[grid.n // 2] / jnp.max(phi_hat)


def sn_ground_state(grid: Grid, mu, kappa, eps, sigma0=1.0, dtau=0.01,
                    n_imag=4000, n_scf=300, mixing=0.5):
    """Ground state of the single-particle SN equation, centred at x = 0.

    Solves the nonlinear eigenproblem (Eq. (sn_eigenproblem) of the paper)

        omega phi = [ -1/(2 mu) d^2/dx^2 - kappa mu^2 (U_eps * |phi|^2) ] phi

    in two stages.

    1. Imaginary-time Strang splitting from a Gaussian seed of width sigma0,
       renormalising after every step. The potential is evaluated on the
       half-propagated state, so the fixed point of this map differs from the
       exact eigenstate by O(dtau). It serves as the starting guess only.
    2. Self-consistent field iteration. The Hamiltonian H[phi] is built as a
       dense n x n real symmetric matrix (the kinetic part is the exact
       spectral second-derivative matrix), its lowest eigenvector is
       computed, and phi is replaced by a `mixing`-weighted average of the
       old and the new vector. The fixed point is the exact discrete
       stationary state.

    Parameters
    ----------
    mu, kappa, eps : mass, self-coupling, softening length.
    sigma0         : width of the Gaussian seed.
    dtau, n_imag   : imaginary-time step and number of steps (stage 1).
    n_scf, mixing  : number of iterations and mixing weight (stage 2).

    Returns
    -------
    phi      : (n,) complex array with zero imaginary part, even in x,
               dx * sum |phi|^2 = 1.
    omega    : eigenvalue <phi| H[phi] |phi>.
    residual : || H[phi] phi - omega phi ||, see `sn_residual`.

    Call `profile_resolution` on the result: a profile narrower than a few
    grid points is not a usable initial state, whatever its residual.
    """
    # Setup: kernel, kinetic spectrum, normalisation with weight dx. All
    # arguments may be traced (the function is vmapped over mu in
    # run_mass_scan.py); n_imag and n_scf must be static Python ints.
    dx, n = grid.dx, grid.n
    k_hat = kernel_hat(grid, eps)
    kin = grid.k**2 / (2.0 * mu)                  # kinetic energy per mode
    half = jnp.exp(-kin * dtau / 2.0)             # imaginary-time half step
    normalise = lambda f: f / jnp.sqrt(jnp.sum(jnp.abs(f) ** 2) * dx)

    def potential(phi):
        """Self-consistent potential V(x) = -kappa mu^2 (U_eps * |phi|^2)(x).

        phi : (n,) profile, normalised with weight dx. Returns a real (n,)
        array; the weight dx of the convolution is inside `k_hat`.
        """
        return -kappa * mu**2 * convolve(jnp.abs(phi) ** 2, k_hat)

    # --- Stage 1: imaginary time ---------------------------------------------
    def imag_step(phi, _):
        """One imaginary-time Strang step, phi -> N K_E V_E K_E phi.

        K_E = exp(-T dtau/2) (applied in Fourier space), V_E = exp(-V dtau)
        with V from the half-propagated state, N = renormalisation to unit
        norm. Repeated application filters out every component except the
        lowest state of the self-consistent Hamiltonian. Signature
        (carry, x) -> (carry, None) as required by `lax.scan`.
        """
        phi = jnp.fft.ifft(jnp.fft.fft(phi) * half)
        phi = phi * jnp.exp(-potential(phi) * dtau)
        phi = jnp.fft.ifft(jnp.fft.fft(phi) * half)
        return normalise(phi), None

    phi, _ = lax.scan(imag_step, gaussian(grid, 0.0, sigma0), None, length=n_imag)
    phi = normalise(jnp.abs(phi))                 # the ground state is nodeless

    # --- Stage 2: self-consistent field --------------------------------------
    # Dense kinetic matrix T = F^{-1} diag(k^2 / 2 mu) F, real and symmetric.
    # Column c is T applied to the unit vector e_c. Each SCF step costs one
    # dense eigendecomposition, O(n^3).
    t_matrix = jnp.fft.ifft(kin[:, None] * jnp.fft.fft(jnp.eye(n), axis=0), axis=0).real

    def scf_step(phi, _):
        """One mixed SCF iteration, phi -> N[(1 - m) phi + m chi].

        chi is the lowest eigenvector of the dense matrix H[phi] = T +
        diag(V[phi]), sign-aligned with phi and normalised with weight dx;
        m = `mixing`, N = renormalisation. Linear mixing damps the
        oscillation of a plain fixed-point iteration. phi stays real
        throughout. Signature (carry, x) -> (carry, None) for `lax.scan`.
        """
        _, vecs = jnp.linalg.eigh(t_matrix + jnp.diag(potential(phi)))
        new = vecs[:, 0]                                    # lowest eigenvector
        # An eigenvector has arbitrary sign; align it with the current iterate.
        new = normalise(jnp.where(jnp.sum(new * phi) < 0.0, -new, new))
        return normalise((1.0 - mixing) * phi + mixing * new), None

    phi, _ = lax.scan(scf_step, phi, None, length=n_scf)
    # Complex dtype, as expected by the two-body code; final quality check.
    phi = phi.astype(jnp.complex128)
    omega, residual = sn_residual(phi, grid, mu, kappa, eps)
    return phi, omega, residual


# =============================================================================
#  4. Two-body initial states
# =============================================================================
# Order of the four configurations in every batch and in every data file.
STATE_NAMES = ("product", "independent", "correlated", "anticorrelated")


def initial_states(phi1, phi2, r0, grid: Grid):
    """The four initial configurations of the paper, Eqs. (psi_I)-(psi_IV).

    `phi1`, `phi2` are the centred single-particle profiles of particle 1 and
    particle 2 (identical for equal masses). The left and right components
    are rigid translations,  phi_{i,L}(x) = phi_i(x + r0/2)  and
    phi_{i,R}(x) = phi_i(x - r0/2), so that initially <x1> - <x2> = -r0 in
    the product state.

        product         Psi_I   = phi_1L(x1) phi_2R(x2)
        independent     Psi_II  = [phi_1L + phi_1R](x1) [phi_2L + phi_2R](x2)
        correlated      Psi_III = phi_1L(x1) phi_2L(x2) + phi_1R(x1) phi_2R(x2)
        anticorrelated  Psi_IV  = phi_1L(x1) phi_2R(x2) + phi_1R(x1) phi_2L(x2)

    Returns a dict name -> (n, n) complex array, each normalised to
    dx^2 * sum |Psi|^2 = 1.

    phi1, phi2 : (n,) complex arrays; r0 : initial separation of the two
    components. The normalisation is applied after superposing, so for
    Psi_II-IV it absorbs the overlap of the left and right components.
    """
    # Left and right copies of each profile (Fourier shifts by -/+ r0/2).
    l1, r1 = translate(phi1, -r0 / 2, grid), translate(phi1, +r0 / 2, grid)
    l2, r2 = translate(phi2, -r0 / 2, grid), translate(phi2, +r0 / 2, grid)
    # jnp.outer(f, g)[i, j] = f(x_i) g(x_j): first factor is particle 1.
    raw = {
        "product": jnp.outer(l1, r2),
        "independent": jnp.outer(l1 + r1, l2 + r2),
        "correlated": jnp.outer(l1, l2) + jnp.outer(r1, r2),
        "anticorrelated": jnp.outer(l1, r2) + jnp.outer(r1, l2),
    }
    norm = lambda psi: psi / jnp.sqrt(jnp.sum(jnp.abs(psi) ** 2) * grid.dx**2)
    return {name: norm(psi) for name, psi in raw.items()}


# =============================================================================
#  5. Observables
# =============================================================================
def schmidt_spectrum(psi, dx):
    """Schmidt eigenvalues lambda_k of Psi, in descending order.

    The singular values s_k of the matrix Psi[i, j] give lambda_k = s_k^2 dx^2,
    with sum_k lambda_k = int |Psi|^2 dx1 dx2 (one factor dx per particle).

    The SVD is taken of the transpose, which has the same singular values.
    Passing Psi itself makes XLA (CPU backend, jax 0.11) assign a column-major
    layout to the state carried through `lax.scan`, and the FFT in the
    propagator then aborts with a layout check failure.

    psi : (n, n) complex array; dx : grid spacing. Returns a real (n,)
    array (all n Schmidt eigenvalues). The factor dx^2 makes lambda_k the
    eigenvalues of the reduced density matrix rho_1(x, x') =
    int Psi(x, y) Psi*(x', y) dy discretised with weight dx, so that
    sum_k lambda_k = norm.
    """
    return jnp.linalg.svd(psi.T, compute_uv=False) ** 2 * dx**2


def entropy(lam):
    """von Neumann entropy -sum lambda ln lambda, with 0 ln 0 = 0.

    lam : real array of Schmidt eigenvalues. Natural logarithm, so a
    two-mode state with equal weights has S = ln 2. Eigenvalues that are
    exactly zero (or not positive) contribute nothing. The double
    `jnp.where` keeps the gradient finite as well as the value.
    """
    safe = jnp.where(lam > 0.0, lam, 1.0)          # avoids log(0) in the unused branch
    return -jnp.sum(jnp.where(lam > 0.0, lam * jnp.log(safe), 0.0))


def marginals(psi, dx):
    """rho1(x1) = int |Psi|^2 dx2  (sum over the second index) and
    rho2(x2) = int |Psi|^2 dx1  (sum over the first index).

    psi : (n, n) array; dx : grid spacing. Returns two real (n,) arrays,
    each normalised to dx * sum rho = norm of psi.
    """
    rho = jnp.abs(psi) ** 2
    return jnp.sum(rho, axis=1) * dx, jnp.sum(rho, axis=0) * dx


def observables(psi, grid: Grid, phys: Phys):
    """All scalar diagnostics of one state, as a dict of jax scalars/arrays.

    Entanglement
        svn       von Neumann entropy of the Schmidt spectrum
        purity    Tr rho_1^2 = sum_k lambda_k^2  (linear entropy = 1 - purity)
        schmidt   the N_SCHMIDT largest Schmidt eigenvalues, descending
    Positions and widths
        x1, x2    <x1>, <x2>
        d_rel     sqrt(<(x1 - x2)^2>), rms relative separation on the line,
                  Eq. (d_rel) of the paper (coordinates in [-L/2, L/2))
        d_rel_ring  the same with the minimum-image distance
                  min(|x1 - x2|, L - |x1 - x2|) used by the interaction. The
                  two agree while p_wrap is negligible.
        pr1, pr2  participation ratios 1 / int rho_i^2 dx of the marginals
    Conserved quantities, Eq. (energy) of the paper
        norm      int |Psi|^2 dx1 dx2
        e_kin     <T1 + T2>
        e_pair    <V_pair> = -gamma mu1 mu2 <U_eps(x1 - x2)>
        e_self    -(kappa/2) sum_i mu_i^2 int int rho_i(x) U_eps(x-y) rho_i(y)
        energy    e_kin + e_pair + e_self
    Box-size diagnostics (both must stay negligible)
        p_edge    P(|x1| > 0.4 L) + P(|x2| > 0.4 L), the sum of the two
                  single-particle probabilities in the outer fifth of the box
                  (an upper bound on the probability that either particle is
                  there)
        p_wrap    P(|x1 - x2| > L/2), probability for which the minimum-image
                  distance differs from the plain distance

    psi  : (n, n) complex state, first index particle 1.
    phys : `Phys` with scalar fields (under `jax.vmap`, one member of a
           batch).
    All integrals are Riemann sums with weight dx per particle. The
    function is pure jax and is called inside the jit-compiled scan of
    `make_evolver`, so every entry is a traced array there.
    """
    # Densities and Schmidt spectrum.
    dx, x = grid.dx, grid.x
    rho = jnp.abs(psi) ** 2                                   # joint density
    rho1, rho2 = jnp.sum(rho, axis=1) * dx, jnp.sum(rho, axis=0) * dx
    lam = schmidt_spectrum(psi, dx)

    # Kinetic energy in Fourier space. Parseval for the unnormalised FFT:
    # sum |psi|^2 = sum |psi_hat|^2 / n^2, hence the factor dx^2 / n^2.
    psi_hat = jnp.fft.fft2(psi)
    kin = grid.k[:, None] ** 2 / (2 * phys.mu1) + grid.k[None, :] ** 2 / (2 * phys.mu2)
    e_kin = jnp.sum(kin * jnp.abs(psi_hat) ** 2) * dx**2 / grid.n**2

    # Pair energy: expectation of the pointwise potential, weight dx^2.
    e_pair = -phys.gamma * phys.mu1 * phys.mu2 * jnp.sum(
        pair_kernel(grid, phys.eps) * rho) * dx**2
    # Self energy with the Hartree factor 1/2.
    # `convolve` carries one dx; the outer integral supplies the second.
    k_hat = kernel_hat(grid, phys.eps)
    e_self = -0.5 * phys.kappa * dx * (
        phys.mu1**2 * jnp.sum(rho1 * convolve(rho1, k_hat))
        + phys.mu2**2 * jnp.sum(rho2 * convolve(rho2, k_hat)))

    # Geometry for the moments and the box diagnostics. `separation` is the
    # plain difference on the line, in (-L, L).
    separation = x[:, None] - x[None, :]                      # x1 - x2 on the grid
    edge = jnp.abs(x) > EDGE_FRACTION * grid.length
    return {
        "norm": jnp.sum(rho) * dx**2,
        "svn": entropy(lam),
        "purity": jnp.sum(lam**2),
        "schmidt": lam[:N_SCHMIDT],
        "x1": jnp.sum(x * rho1) * dx,
        "x2": jnp.sum(x * rho2) * dx,
        "d_rel": jnp.sqrt(jnp.sum(separation**2 * rho) * dx**2),
        "d_rel_ring": jnp.sqrt(jnp.sum(minimum_image(separation, grid.length) ** 2 * rho) * dx**2),
        "pr1": 1.0 / (jnp.sum(rho1**2) * dx),
        "pr2": 1.0 / (jnp.sum(rho2**2) * dx),
        "e_kin": e_kin,
        "e_pair": e_pair,
        "e_self": e_self,
        "energy": e_kin + e_pair + e_self,
        "p_edge": jnp.sum(jnp.where(edge, rho1 + rho2, 0.0)) * dx,
        "p_wrap": jnp.sum(jnp.where(jnp.abs(separation) > grid.length / 2, rho, 0.0)) * dx**2,
    }


def short_time_coefficient(phi1, phi2, grid: Grid, phys: Phys):
    """Coefficient C of the short-time growth S_L(t) = C t^2 + O(t^3) of the
    linear entropy of a product state Psi(0) = phi1(x1) phi2(x2),

        C = 2 <V_res^2>,
        V_res = V_pair - <V_pair>_2(x1) - <V_pair>_1(x2) + <V_pair>_12,

    Eq. (SL_residual) of the paper, with V_pair = -gamma mu1 mu2 U_eps(x1 - x2)
    and the averages taken with the densities |phi1|^2 and |phi2|^2. For a
    given initial state C depends on the pair potential only; kappa does not
    enter. `phi1`, `phi2` are the single-particle factors at their actual
    positions (already translated), each normalised to dx * sum |phi|^2 = 1.

    The double integrals are matrix-vector products with weight dx per
    particle: <f>_12 = dx^2 rho1^T f rho2. Returns a real scalar (units of
    1/time^2 with hbar = 1).
    """
    dx = grid.dx
    rho1, rho2 = jnp.abs(phi1) ** 2, jnp.abs(phi2) ** 2
    v = -phys.gamma * phys.mu1 * phys.mu2 * pair_kernel(grid, phys.eps)   # v[i, j] = V(x_i, x_j)
    mean_2 = v @ rho2 * dx                    # <V>_2 as a function of x1
    mean_1 = rho1 @ v * dx                    # <V>_1 as a function of x2
    mean_12 = rho1 @ v @ rho2 * dx**2
    # Remove the parts of V that act on one particle only; C = 2 <V_res^2>_12.
    v_res = v - mean_2[:, None] - mean_1[None, :] + mean_12
    return 2.0 * (rho1 @ v_res**2 @ rho2) * dx**2


# =============================================================================
#  6. Real-time evolution
# =============================================================================
def make_evolver(grid: Grid, dt: float, steps_per_record: int, n_records: int):
    """Build the jit-compiled propagator.

    The returned function

        psi_final, obs = evolve(psi0, phys)

    advances `psi0` by n_records * steps_per_record Strang steps of size dt.
    `obs` is the dict of `observables` evaluated after every block of
    `steps_per_record` steps; each entry has a leading axis of length
    n_records, and entry k belongs to the time (k + 1) * steps_per_record * dt
    after the start. The state at the start is not included: evaluate
    `observables(psi0, grid, phys)` for that record.

    For a batch, use `jax.vmap(evolve)(psi0_batch, phys_batch)`, where
    `phys_batch` is a `Phys` of arrays.

    Within one block the kinetic half steps of neighbouring Strang steps are
    merged,
        K(dt/2) [V(dt) K(dt)]^(m-1) V(dt) K(dt/2),     m = steps_per_record,
    which equals m Strang steps  [K(dt/2) V(dt) K(dt/2)]^m  because
    K(dt/2) K(dt/2) = K(dt), and saves one FFT pair per step.

    Parameters
    ----------
    grid             : `Grid`, closed over (static under jit).
    dt               : time step (Python float, static).
    steps_per_record : Strang steps per recorded time, m >= 1 (static).
    n_records        : number of recorded times, length of `lax.scan`.

    Structure: `lax.scan` over n_records blocks; each block is a
    `lax.fori_loop` over m - 1 merged steps plus the closing half step,
    followed by `observables`. Only `psi0` and `phys` are traced, so one
    compilation serves every `phys` and, under `jax.vmap`, every batch of
    the same size.
    """
    if steps_per_record < 1 or n_records < 1:
        raise ValueError("steps_per_record and n_records must be >= 1")

    def evolve(psi0, phys: Phys):
        """Advance psi0 by n_records blocks of steps_per_record Strang steps.

        psi0 : (n, n) complex128 state; phys : `Phys` of scalars.
        Returns (psi_final, obs): the (n, n) state at time
        n_records * steps_per_record * dt, and the dict of `observables`
        stacked along a leading axis of length n_records.
        """
        # --- Setup, done once per call: propagators, kernel, pair potential ---
        # Kinetic energy of mode (k1, k2); each particle has its own mass.
        kin = (grid.k[:, None] ** 2 / (2 * phys.mu1)
               + grid.k[None, :] ** 2 / (2 * phys.mu2))
        k_half = jnp.exp(-0.5j * kin * dt)
        k_full = jnp.exp(-1.0j * kin * dt)
        k_hat = kernel_hat(grid, phys.eps)
        # The pair potential is linear and time independent: build it once.
        v_pair = -phys.gamma * phys.mu1 * phys.mu2 * pair_kernel(grid, phys.eps)

        def kinetic(psi, propagator):
            """Exact free propagation: ifft2( propagator * fft2(psi) ).

            `propagator` is k_half or k_full, an (n, n) array of phases
            exp(-i tau [k1^2/(2 mu1) + k2^2/(2 mu2)]) in FFT order. The 2D
            FFT transforms both particle coordinates; the 1/n^2 of ifft2
            makes the pair fft2/ifft2 the identity.
            """
            return jnp.fft.ifft2(jnp.fft.fft2(psi) * propagator)

        def potential(psi):
            """exp(-i V[rho] dt) Psi with V built from the current marginals.

            V_ij = -kappa mu1^2 (U_eps * rho1)_i - kappa mu2^2 (U_eps * rho2)_j
                   - gamma mu1 mu2 U_eps(d_ij).
            The phase factor leaves |Psi|^2, hence rho1, rho2 and V,
            unchanged, so this is the exact solution of i dPsi/dt = V[rho] Psi
            over one step dt.
            """
            rho1, rho2 = marginals(psi, grid.dx)
            # Self-potential of particle 1 depends on x1 only (broadcast along
            # the second index), that of particle 2 on x2 only.
            v_self = -phys.kappa * (
                phys.mu1**2 * convolve(rho1, k_hat)[:, None]
                + phys.mu2**2 * convolve(rho2, k_hat)[None, :])
            return psi * jnp.exp(-1j * (v_self + v_pair) * dt)

        def block(psi, _):
            """m = steps_per_record Strang steps with merged kinetic factors,
            K(dt/2) [V K(dt)]^(m-1) V K(dt/2), then the observables.

            Signature (carry, x) -> (carry, output) for `lax.scan`; the
            state returned is a full Strang state (both half steps applied),
            so the observables refer to time (k + 1) m dt exactly.
            """
            # Opening half step of the first Strang step.
            psi = kinetic(psi, k_half)
            # m - 1 times: potential step, then the two adjacent kinetic half
            # steps merged into one full step.
            psi = lax.fori_loop(
                0, steps_per_record - 1,
                lambda _, p: kinetic(potential(p), k_full), psi)
            # Last potential step and closing half step.
            psi = kinetic(potential(psi), k_half)
            return psi, observables(psi, grid, phys)

        # n_records blocks; observables are stacked along a new leading axis.
        return lax.scan(block, psi0, None, length=n_records)

    return jax.jit(evolve)


def run_batch(grid: Grid, psi0, phys: Phys, dt, t_max, record_dt=0.1, n_segments=4):
    """Evolve a batch of runs and collect time series and wavefunction snapshots.

    Parameters
    ----------
    psi0       : (B, n, n) initial states.
    phys       : `Phys` whose fields are arrays of shape (B,).
    dt         : time step of the Strang scheme.
    t_max      : final time.
    record_dt  : spacing of the recorded observables (a multiple of dt).
    n_segments : the wavefunctions are stored at the n_segments + 1 equally
                 spaced times 0, t_max/n_segments, ..., t_max.

    Returns a dict of numpy arrays:
        t          (R,)             recorded times, t[k] = k * record_dt,
                                    R = t_max/record_dt + 1 (t = 0 included)
        t_snap     (n_segments+1,)  snapshot times
        psi_snap   (B, n_segments+1, n, n) complex64 snapshots
        <name>     (B, R) or (B, R, N_SCHMIDT), one entry per `observables` key
    The whole batch advances inside one vmapped, jit-compiled call per segment.

    Splitting the run into n_segments calls of the same compiled function
    gives access to the intermediate states for the snapshots; the state
    is carried from one call to the next unchanged (complex128), so the
    segmentation does not affect the result. Only the stored snapshots are
    rounded to complex64. The t = 0 record is evaluated separately with a
    vmapped `observables`.
    """
    # Integer step counts; refuse times that are not multiples of dt and
    # record_dt (relative tolerances absorb floating-point division).
    steps_per_record = int(round(record_dt / dt))
    records_per_segment = int(round(t_max / n_segments / record_dt))
    if abs(steps_per_record * dt - record_dt) > 1e-12 * record_dt:
        raise ValueError("record_dt must be a multiple of dt")
    if abs(records_per_segment * n_segments * record_dt - t_max) > 1e-9 * t_max:
        raise ValueError("t_max/n_segments must be a multiple of record_dt")

    evolve = jax.vmap(make_evolver(grid, dt, steps_per_record, records_per_segment))
    # Record at t = 0, with a time axis of length 1 so that it concatenates.
    obs0 = jax.vmap(lambda p, ph: observables(p, grid, ph))(psi0, phys)
    series = {key: [np.asarray(val)[:, None]] for key, val in obs0.items()}
    snaps = [np.asarray(psi0, dtype=np.complex64)]

    psi = psi0
    for _ in range(n_segments):                 # one compiled call per segment
        psi, obs = evolve(psi, phys)
        for key, val in obs.items():
            series[key].append(np.asarray(val))
        snaps.append(np.asarray(psi, dtype=np.complex64))

    # Join the t = 0 record and the segments along the time axis (axis 1;
    # axis 0 is the batch).
    out = {key: np.concatenate(val, axis=1) for key, val in series.items()}
    out["t"] = np.arange(n_segments * records_per_segment + 1) * record_dt
    out["t_snap"] = np.linspace(0.0, t_max, n_segments + 1)
    out["psi_snap"] = np.stack(snaps, axis=1)
    return out


# =============================================================================
#  7. Relative-coordinate Wigner function
# =============================================================================
def wigner_momentum_grid(grid: Grid):
    """Relative-momentum grid of `relative_wigner`, ascending:
    p = pi * fftfreq(n, dx), i.e. |p| < pi/(2 dx) with spacing pi/L.

    The factor pi (not 2 pi) appears because the Wigner transform pairs p
    with 2 s: exp(-2 i p s). After `fftshift` the array runs from
    -pi/(2 dx) to pi/(2 dx) - pi/L. Returns a real (n,) array.
    """
    return jnp.fft.fftshift(jnp.pi * jnp.fft.fftfreq(grid.n, d=grid.dx))


def relative_wigner(psi, grid: Grid, mu1, mu2):
    """W_rel(r, p_rel), Eqs. (rho_rel)-(wigner_rel) of the paper.

    Coordinates:  r = x1 - x2,  X = (mu1 x1 + mu2 x2)/(mu1 + mu2), and with
    a = mu2/(mu1 + mu2), b = mu1/(mu1 + mu2) the inverse map is x1 = X + a r,
    x2 = X - b r. The conjugate momentum is p_rel = a p1 - b p2. The centre of
    mass is traced out,

        rho_rel(r, r') = int dX Psi(X + a r, X - b r) Psi*(X + a r', X - b r'),
        W_rel(r, p)    = (1/pi) int ds rho_rel(r + s, r - s) exp(-2 i p s).

    Evaluation without interpolation. Substituting x1 = X + a (r + s) gives

        rho_rel(r + s, r - s)
          = int dx1 Psi(x1, x1 - r - s) Psi*(x1 - 2 a s, x1 - r - (a - b) s).

    For r and s on the grid the first factor is a grid value. The second is
    the wavefunction shifted by (2 a s, (a - b) s) in (x1, x2), obtained
    exactly by a Fourier shift (for equal masses the shifts are grid
    multiples). The transform over s is one FFT, which fixes the momentum
    grid (see `wigner_momentum_grid`).

    Returns
    -------
    r : (n,) relative coordinate (same values as grid.x)
    p : (n,) relative momentum, ascending
    w : (n, n) real array, w[i_r, i_p], with sum(w) * dr * dp = 1.

    Limits of validity. Momentum components beyond |p| = pi/(2 dx) are
    aliased, so the grid must resolve the relative momentum of the state. The
    Fourier shift is periodic: the state is moved by up to 2 max(a, b) |s|
    with |s| <= L/2, so it must occupy a small part of the box, otherwise its
    periodic image contributes at the largest |s|.

    psi : (n, n) complex128 state; mu1, mu2 : masses (scalars, may be
    traced). Cost: n Fourier shifts of the full (n, n) state, i.e. O(n^3
    log n); `lax.map` evaluates them sequentially to bound the memory.
    """
    # Index bookkeeping: relative coordinate and shift on the same grid.
    n, dx = grid.n, grid.dx
    a, b = mu2 / (mu1 + mu2), mu1 / (mu1 + mu2)
    i = jnp.arange(n)
    signed = i - n // 2                       # r_m = signed[m] * dx, same for s
    # Column index of x2 = x1 - r_m for every row index of x1 (periodic).
    col = (i[:, None] - signed[None, :]) % n

    def to_relative(f):
        """f[i, j] = f(x_i, x_j)  ->  d[i, m] = f(x_i, x_i - r_m)."""
        return jnp.take_along_axis(f, col, axis=1)

    # First factor Psi(x1, x1 - r) for all (x1, r); FFT of Psi for the shifts.
    d = to_relative(psi)
    psi_hat = jnp.fft.fft2(psi)

    def one_s(m_s):
        """rho_rel(r + s, r - s) for all r, at s = m_s * dx.

        m_s : integer shift index in [-n/2, n/2). Returns a complex (n,)
        array indexed like r. Second factor: Psi shifted by (2 a s,
        (a - b) s), mapped to (x1, x1 - r - ...) coordinates; first factor:
        `d` with the separation index moved by m_s; then the dx1 integral.
        """
        s = m_s * dx
        # f(x1 - u, x2 - v) has Fourier phase exp(-i k1 u - i k2 v).
        phase = jnp.exp(-1j * (grid.k[:, None] * 2 * a * s
                               + grid.k[None, :] * (a - b) * s))
        shifted = to_relative(jnp.fft.ifft2(psi_hat * phase))
        # Column m of `d` holds separation r_m; rolling by -m_s moves the
        # value at separation r + s into the column of r.
        first = jnp.roll(d, -m_s, axis=1)
        return dx * jnp.sum(first * jnp.conj(shifted), axis=0)   # int dx1

    # rho_rel(r + s, r - s) on the full (r, s) grid, s ascending in columns.
    g = lax.map(one_s, signed).T              # g[i_r, i_s]
    # Fourier transform over s. `ifftshift` moves s = 0 to index 0, so the
    # FFT kernel exp(-2 pi i k m / n) equals exp(-2 i p_k s_m) with
    # p_k = pi k / (n dx). The weight dx is the measure ds.
    w = jnp.fft.fft(jnp.fft.ifftshift(g, axes=1), axis=1) * dx / jnp.pi
    w = jnp.fft.fftshift(w, axes=1).real      # ascending p
    return grid.x, wigner_momentum_grid(grid), w


def make_wigner(grid: Grid):
    """jit-compiled `relative_wigner` for a fixed grid:
    r, p, w = make_wigner(grid)(psi, mu1, mu2).

    The grid is closed over (static); psi, mu1, mu2 are traced, so one
    compilation serves all states and masses on that grid. Reuse the
    returned function across snapshots to avoid recompilation.
    """
    return jax.jit(lambda psi, mu1, mu2: relative_wigner(psi, grid, mu1, mu2))
