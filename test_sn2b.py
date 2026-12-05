"""
test_sn2b.py -- independent checks of the library sn2b.py.

PURPOSE
-------
Every test compares the library with a result obtained another way: a direct
sum, a dense-matrix reference written in plain numpy, an analytic formula, or
an exact property of the model. No test compares the library with itself.

USAGE
-----
    python test_sn2b.py

OUTPUT
------
One line per check with the measured deviation and its tolerance. The script
ends with "ALL CHECKS PASSED" and exit status 0, or lists the failed checks
and exits with status 1.

TOLERANCES
----------
Checks of exact identities (quadrature, FFT bookkeeping, conservation of the
norm, isospectrality, analytic Wigner function) use tolerances between 1e-10
and 1e-12, a few orders above round-off. Checks that carry a discretisation
error state where the tolerance comes from next to the check.

LIST OF CHECKS
--------------
1   FFT convolution against the direct minimum-image Riemann sum
2   24 Strang steps and all observables against a dense numpy reference
    (unequal masses, complex entangled state)
2b  line and ring separation, p_wrap, for two packets at opposite edges
2c  short-time growth of the linear entropy against short_time_coefficient
3   stationary SN profile: residual, norm, resolution, translation,
    stationarity in real time
4   initial states: norm, positions, entropy against the analytic value
5   norm conservation, second-order energy drift, Schmidt spectrum
    unchanged at gamma = 0
6   second order of the integrator from S_vN at three time steps
7   relative Wigner function against analytic and direct formulas
8   vmap batch and run_batch time bookkeeping against a single run

WORKFLOW
--------
Step 0 of reproduce_all.sh. Writes no files.

REQUIREMENTS
------------
sn2b.py in the same directory, jax, numpy. Runs on the CPU in under a minute.
"""

import sys
import time

import numpy as np

import sn2b
from sn2b import jax, jnp

FAILED = []


def check(name, value, tol):
    """Print one check and remember it if |value| >= tol.

    name : description printed with the result; value : measured deviation
    (signed or absolute); tol : tolerance. A NaN value fails, because
    abs(NaN) < tol is False. Failed names are collected in FAILED.
    """
    ok = bool(abs(value) < tol)
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {value:.3e} (tol {tol:.0e})")
    if not ok:
        FAILED.append(name)


# =============================================================================
#  Plain-numpy reference implementation (shares no code with sn2b.py)
# =============================================================================
def reference_setup(n, length, mu1, mu2, eps, dt):
    """Dense operators on the grid: minimum-image kernel matrix U[i, j] and
    the kinetic half-step matrices of both particles, built from explicit
    plane waves instead of the FFT.

    The plane-wave matrix P[i, m] = exp(i x_i k_m)/sqrt(n) is unitary, so a
    function f(k) of the momentum becomes the dense matrix P diag(f) P^H.
    Returns x, dx, U (n, n), the kinetic matrices T1, T2 and the half-step
    propagators K1 = exp(-i T1 dt/2), K2 = exp(-i T2 dt/2).
    """
    dx = length / n
    x = (np.arange(n) - n // 2) * dx
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    d = np.abs(x[:, None] - x[None, :])
    u = 1.0 / np.sqrt(np.minimum(d, length - d) ** 2 + eps**2)
    plane = np.exp(1j * np.outer(x, k)) / np.sqrt(n)            # unitary, columns = modes
    t1 = (plane * (k**2 / (2 * mu1))) @ plane.conj().T          # dense kinetic matrices
    t2 = (plane * (k**2 / (2 * mu2))) @ plane.conj().T
    k1 = (plane * np.exp(-0.5j * k**2 / (2 * mu1) * dt)) @ plane.conj().T
    k2 = (plane * np.exp(-0.5j * k**2 / (2 * mu2) * dt)) @ plane.conj().T
    return x, dx, u, t1, t2, k1, k2


def reference_step(psi, dx, u, k1, k2, mu1, mu2, kappa, gamma, dt):
    """One Strang step, written out without merging and without FFTs.

    Psi -> K1 Psi K2^T acts with K1 on the first index (particle 1) and K2
    on the second. The convolutions are explicit sums dx * U @ rho.
    """
    psi = k1 @ psi @ k2.T                                       # kinetic half step
    rho = np.abs(psi) ** 2
    rho1, rho2 = rho.sum(axis=1) * dx, rho.sum(axis=0) * dx
    v = (-kappa * mu1**2 * (dx * u @ rho1)[:, None]             # direct convolution sums
         - kappa * mu2**2 * (dx * u @ rho2)[None, :]
         - gamma * mu1 * mu2 * u)
    psi = psi * np.exp(-1j * v * dt)
    return k1 @ psi @ k2.T


def reference_observables(psi, x, dx, u, t1, t2, length, mu1, mu2, kappa, gamma):
    """Observables from their definitions, with dense matrices.

    The Schmidt eigenvalues are obtained as eigenvalues of the reduced
    density matrix dx^2 Psi Psi^H (not by SVD), and the kinetic energy from
    the dense matrices T1, T2 (not by FFT). Eigenvalues below 1e-300 are
    dropped before the entropy is taken.
    """
    rho = np.abs(psi) ** 2
    rho1, rho2 = rho.sum(axis=1) * dx, rho.sum(axis=0) * dx
    lam = np.linalg.eigvalsh(psi @ psi.conj().T * dx**2)[::-1]  # reduced density matrix
    lam = lam[lam > 1e-300]
    line = x[:, None] - x[None, :]                                # separation on the line
    ring = np.minimum(np.abs(line), length - np.abs(line))         # minimum-image separation
    e_kin = (np.vdot(psi, t1 @ psi) + np.vdot(psi, psi @ t2.T)).real * dx**2
    return {
        "norm": rho.sum() * dx**2,
        "svn": -np.sum(lam * np.log(lam)),
        "purity": np.sum(lam**2),
        "x1": np.sum(x * rho1) * dx,
        "x2": np.sum(x * rho2) * dx,
        "d_rel": np.sqrt(np.sum(line**2 * rho) * dx**2),
        "d_rel_ring": np.sqrt(np.sum(ring**2 * rho) * dx**2),
        "pr1": 1.0 / (np.sum(rho1**2) * dx),
        "pr2": 1.0 / (np.sum(rho2**2) * dx),
        "e_kin": e_kin,
        "e_pair": -gamma * mu1 * mu2 * np.sum(u * rho) * dx**2,
        "e_self": -0.5 * kappa * dx**2 * (mu1**2 * rho1 @ u @ rho1 + mu2**2 * rho2 @ u @ rho2),
    }


# =============================================================================
#  Tests
# =============================================================================
def test_convolution():
    """FFT convolution = direct Riemann sum with minimum-image distance."""
    print("1. convolution and quadrature weight")
    g = sn2b.make_grid(128, 30.0)
    eps = 0.2
    rho = np.abs(np.asarray(sn2b.gaussian(g, 1.3, 0.7))) ** 2
    x = np.asarray(g.x)
    d = np.abs(x[:, None] - x[None, :])
    d = np.minimum(d, g.length - d)
    direct = g.dx * (1.0 / np.sqrt(d**2 + eps**2)) @ rho
    fft = np.asarray(sn2b.convolve(jnp.asarray(rho), sn2b.kernel_hat(g, eps)))
    check("max |fft - direct sum|", np.max(np.abs(fft - direct)), 1e-12)
    # A unit-mass density seen from distance 10 gives U ~ 1/10. A missing
    # weight dx would give 1/(10 dx) = 0.43 here. The tolerance covers the
    # finite width of the density, the softening and the periodic image.
    check("U*rho at distance 10 minus 1/10", fft[np.argmin(np.abs(x - 11.3))] - 0.1, 2e-3)


def test_reference_propagator():
    """Wavefunction and observables against the plain-numpy reference, for
    unequal masses, kappa != gamma and a complex entangled initial state."""
    print("2. propagator and observables against a dense numpy reference")
    n, length, dt, steps = 32, 20.0, 0.01, 24
    mu1, mu2, kappa, gamma, eps = 3.0, 1.0, 0.7, 1.3, 0.3
    x, dx, u, t1, t2, k1, k2 = reference_setup(n, length, mu1, mu2, eps, dt)
    # Entangled, non-symmetric state with momentum in both particles.
    f = lambda x0, s, p: np.exp(-(x - x0) ** 2 / (4 * s**2) + 1j * p * x)
    psi0 = np.outer(f(-2.0, 0.9, 0.8), f(2.5, 1.1, -0.5)) + 0.6j * np.outer(f(1.0, 0.7, -0.3), f(-1.5, 1.3, 0.4))
    psi0 /= np.sqrt(np.sum(np.abs(psi0) ** 2) * dx**2)

    ref = psi0.copy()
    for _ in range(steps):
        ref = reference_step(ref, dx, u, k1, k2, mu1, mu2, kappa, gamma, dt)

    g = sn2b.make_grid(n, length)
    phys = sn2b.Phys(mu1, mu2, kappa, gamma, eps)
    # 3 records of 8 merged steps each = 24 Strang steps.
    psi, obs = sn2b.make_evolver(g, dt, 8, 3)(jnp.asarray(psi0), phys)
    check("max |psi - reference| after 24 steps", np.max(np.abs(np.asarray(psi) - ref)), 1e-11)
    ref_obs = reference_observables(ref, x, dx, u, t1, t2, length, mu1, mu2, kappa, gamma)
    for key, val in ref_obs.items():
        check(f"observable {key}", float(obs[key][-1]) - val, 1e-10)
    check("observable energy", float(obs["energy"][-1]) - (ref_obs["e_kin"] + ref_obs["e_pair"] + ref_obs["e_self"]), 1e-10)


def test_separation_definitions():
    """d_rel is the separation on the line, d_rel_ring the periodic one. A
    product of two narrow packets near opposite ends of the box tells them
    apart without any propagation: the packets are 2a apart on the line and
    L - 2a apart around the ring."""
    print("2b. line and ring separation")
    g = sn2b.make_grid(128, 40.0)
    a, sigma = 17.0, 0.4                                            # packets at -17 and +17
    psi = jnp.outer(sn2b.gaussian(g, -a, sigma), sn2b.gaussian(g, +a, sigma))
    o = sn2b.observables(psi, g, sn2b.Phys(1.0, 1.0, 1.0, 1.0, 0.5))
    # Independent Gaussians: <(x1 - x2)^2> = (2a)^2 + 2 sigma^2 on the line.
    check("d_rel (line) - analytic", float(o["d_rel"]) - np.sqrt((2 * a) ** 2 + 2 * sigma**2), 1e-10)
    check("d_rel_ring - analytic", float(o["d_rel_ring"]) - np.sqrt((g.length - 2 * a) ** 2 + 2 * sigma**2), 1e-10)
    check("p_wrap - 1 (all weight beyond L/2)", float(o["p_wrap"]) - 1.0, 1e-10)


def test_short_time_growth():
    """The linear entropy of a product state grows as C t^2 with
    C = 2 <V_res^2> from `short_time_coefficient`, for any kappa."""
    print("2c. short-time growth of the linear entropy")
    g = sn2b.make_grid(64, 24.0)
    f1, f2 = sn2b.gaussian(g, -1.2, 0.8), sn2b.gaussian(g, 1.0, 1.1)
    psi0 = jnp.outer(f1, f2)
    ratio = []
    for kappa in (0.0, 2.0):
        phys = sn2b.Phys(1.7, 0.8, kappa, 1.3, 0.6)
        c = float(sn2b.short_time_coefficient(f1, f2, g, phys))
        # t = 0.01 in 20 steps: the splitting error is far below the O(t) correction.
        _, o = sn2b.make_evolver(g, 5e-4, 20, 1)(psi0, phys)
        ratio.append((1.0 - float(o["purity"][0])) / 0.01**2 / c)
    print(f"  S_L / (C t^2) at t = 0.01: {ratio[0]:.5f} (kappa = 0), {ratio[1]:.5f} (kappa = 2)")
    # The next term of the expansion is of relative order t; 1e-2 leaves room for it.
    check("S_L/(C t^2) - 1, kappa = 0", ratio[0] - 1.0, 1e-2)
    check("S_L/(C t^2) - 1, kappa = 2", ratio[1] - 1.0, 1e-2)
    check("kappa dependence of S_L at short time", ratio[0] - ratio[1], 1e-3)


def test_ground_state():
    """The SN profile solves the eigenproblem, is resolved by the grid, stays
    a solution after translation, and is stationary in real time."""
    print("3. SN ground state")
    g = sn2b.make_grid(256, 40.0)
    mu, kappa, eps = 1.0, 1.0, 0.2
    phi, omega, res = sn2b.sn_ground_state(g, mu, kappa, eps)
    check("eigen-equation residual", float(res), 1e-10)
    check("norm - 1", float(jnp.sum(jnp.abs(phi) ** 2) * g.dx) - 1.0, 1e-12)
    points, nyquist = sn2b.profile_resolution(phi, g)
    print(f"  resolution: {float(points):.1f} grid points per width, Nyquist ratio {float(nyquist):.1e}")
    check("Nyquist-mode amplitude of the profile", float(nyquist), 1e-8)
    # Translation by 3.0 = 19.2 dx is off the grid; a resolved profile must
    # remain a stationary state.
    shifted = sn2b.translate(phi, 3.0, g)
    check("residual after off-grid translation", float(sn2b.sn_residual(shifted, g, mu, kappa, eps)[1]), 1e-8)
    # Real time with gamma = 0: two stationary profiles do not move. What
    # remains is the O(dt^2) splitting error of the real-time scheme.
    phys = sn2b.Phys(1.0, 1.0, kappa, 0.0, eps)
    psi0 = sn2b.initial_states(phi, phi, 6.0, g)["product"]
    psi, _ = sn2b.make_evolver(g, 0.01, 100, 5)(psi0, phys)
    drift = float(jnp.max(jnp.abs(jnp.abs(psi) ** 2 - jnp.abs(psi0) ** 2)))
    check("density change of stationary product, t = 5, gamma = 0", drift, 1e-5)


def test_initial_states():
    """Normalisation, Schmidt spectrum and entropy of the four states against
    the analytic expressions of the paper for Gaussian components."""
    print("4. initial states")
    g = sn2b.make_grid(128, 40.0)
    r0, sigma0 = 6.0, 1.0
    phi = sn2b.gaussian(g, 0.0, sigma0)
    st = sn2b.initial_states(phi, phi, r0, g)
    phys = sn2b.Phys(1.0, 1.0, 1.0, 1.0, 0.2)
    s = np.exp(-r0**2 / (8 * sigma0**2))                 # overlap of the two Gaussians
    lam_p, lam_m = (1 + s) ** 2 / (2 * (1 + s**2)), (1 - s) ** 2 / (2 * (1 + s**2))
    s_cat = -lam_p * np.log(lam_p) - lam_m * np.log(lam_m)
    for name, s_exact in (("product", 0.0), ("independent", 0.0), ("correlated", s_cat), ("anticorrelated", s_cat)):
        o = sn2b.observables(st[name], g, phys)
        check(f"{name}: norm - 1", float(o["norm"]) - 1.0, 1e-12)
        check(f"{name}: S_vN - analytic", float(o["svn"]) - s_exact, 1e-10)
    o = sn2b.observables(st["product"], g, phys)
    check("product: <x1> + r0/2 (particle 1 on the left)", float(o["x1"]) + r0 / 2, 1e-10)
    check("product: <x2> - r0/2 (particle 2 on the right)", float(o["x2"]) - r0 / 2, 1e-10)


def test_conservation_and_isospectrality():
    """Norm is conserved to round-off; the energy drift is second order in dt;
    gamma = 0 leaves the Schmidt spectrum of an entangled, non-stationary
    state with unequal masses unchanged."""
    print("5. conservation laws")
    g = sn2b.make_grid(128, 40.0)
    phi = sn2b.gaussian(g, 0.0, 1.0)
    states = sn2b.initial_states(phi, phi, 6.0, g)
    phys = sn2b.Phys(2.0, 1.0, 1.0, 1.0, 0.5)
    e0 = float(sn2b.observables(states["product"], g, phys)["energy"])
    drift = []
    for dt, m in ((0.02, 25), (0.01, 50)):                       # both reach t = 10
        _, o = sn2b.make_evolver(g, dt, m, 20)(states["product"], phys)
        drift.append(float(jnp.max(jnp.abs(o["energy"] - e0))) / abs(e0))
        check(f"norm drift, dt = {dt}", float(jnp.max(jnp.abs(o["norm"] - 1.0))), 1e-12)
    print(f"  relative energy drift: {drift[0]:.2e} (dt = 0.02), {drift[1]:.2e} (dt = 0.01)")
    # Strang splitting: the drift must fall by 4 when dt is halved.
    check("energy-drift ratio minus 4", drift[0] / drift[1] - 4.0, 0.5)
    # Box diagnostic: nothing is at the edge at the start; a dispersing Gaussian
    # reaches the outer fifth of an L = 40 box by t = 10 (value printed, not a
    # pass/fail criterion; production runs use a larger box).
    check("p_edge at t = 0.5", float(o["p_edge"][0]), 1e-10)
    print(f"  p_edge at t = 10 in this L = 40 box: {float(o['p_edge'][-1]):.1e}")

    phys0 = phys._replace(gamma=0.0)                              # self-field only
    lam0 = sn2b.observables(states["anticorrelated"], g, phys0)["schmidt"]
    _, o = sn2b.make_evolver(g, 0.01, 50, 20)(states["anticorrelated"], phys0)
    check("Schmidt spectrum change at gamma = 0",
          float(jnp.max(jnp.abs(o["schmidt"] - lam0[None, :]))), 1e-10)


def test_time_step_order():
    """Halving dt reduces the error of S_vN(t = 5) by 4 (second order)."""
    print("6. order of the integrator")
    g = sn2b.make_grid(128, 40.0)
    phi = sn2b.gaussian(g, 0.0, 1.0)
    psi0 = sn2b.initial_states(phi, phi, 6.0, g)["independent"]
    phys = sn2b.Phys(1.0, 1.0, 1.0, 1.0, 0.5)
    s = []
    for dt, m in ((0.04, 125), (0.02, 250), (0.0025, 2000)):     # last one is the reference
        _, o = sn2b.make_evolver(g, dt, m, 1)(psi0, phys)
        s.append(float(o["svn"][0]))
    check("error ratio (dt = 0.04)/(dt = 0.02) minus 4", (s[0] - s[2]) / (s[1] - s[2]) - 4.0, 0.3)


def test_wigner():
    """W_rel against the analytic result for a product of two Gaussians with
    momenta, for equal and unequal masses, plus marginal and negativity."""
    print("7. relative Wigner function")
    g = sn2b.make_grid(128, 40.0)
    wig = sn2b.make_wigner(g)
    x = np.asarray(g.x)
    x01, x02, s1, s2, p1, p2 = -2.0, 2.5, 0.9, 1.2, 1.0, -0.6
    f = lambda x0, s, p: np.exp(-(x - x0) ** 2 / (4 * s**2) + 1j * p * x)
    psi = np.outer(f(x01, s1, p1), f(x02, s2, p2))
    psi = jnp.asarray(psi / np.sqrt(np.sum(np.abs(psi) ** 2) * g.dx**2))
    for mu1, mu2 in ((1.0, 1.0), (3.0, 1.0), (1.0, 4.0)):
        a, b = mu2 / (mu1 + mu2), mu1 / (mu1 + mu2)
        r, p, w = (np.asarray(arr) for arr in wig(psi, mu1, mu2))
        dr, dp = r[1] - r[0], p[1] - p[0]
        # Independent Gaussians: r = x1 - x2 and p_rel = a p1 - b p2 are
        # uncorrelated, with var(r) = s1^2 + s2^2 and
        # var(p_rel) = a^2/(4 s1^2) + b^2/(4 s2^2).
        var_r, var_p = s1**2 + s2**2, a**2 / (4 * s1**2) + b**2 / (4 * s2**2)
        exact = (np.exp(-((r[:, None] - (x01 - x02)) ** 2) / (2 * var_r)
                        - (p[None, :] - (a * p1 - b * p2)) ** 2 / (2 * var_p))
                 / (2 * np.pi * np.sqrt(var_r * var_p)))
        # For unequal masses the Fourier shift moves the state by up to
        # 2 max(a, b) |s| <= 1.6 * L/2, so its periodic image re-enters the
        # box at the largest |s|. With these Gaussians in L = 40 that image
        # contributes at the 1e-8 level; the error falls with the box size.
        check(f"mu = {mu1:g}:{mu2:g}  max |W - analytic|", np.max(np.abs(w - exact)), 1e-7)
        check(f"mu = {mu1:g}:{mu2:g}  normalisation - 1", w.sum() * dr * dp - 1.0, 1e-10)
    # Product of non-Gaussian factors, equal masses: the definition reduces to
    # W_rel(r, p) = |int f*(x) exp(2 i p x) g(x - r) dx|^2 / pi, evaluated here
    # by direct sums at a few phase-space points.
    f = np.asarray(sn2b.gaussian(g, -1.5, 0.7)) * (1.0 + 0.6 * np.tanh(x + 1.5)) * np.exp(0.4j * x)
    h = np.asarray(sn2b.gaussian(g, 2.0, 1.0)) * (1.0 + 0.5 * np.cos(1.3 * x)) * np.exp(-0.7j * x)
    f, h = f / np.sqrt(np.sum(np.abs(f) ** 2) * g.dx), h / np.sqrt(np.sum(np.abs(h) ** 2) * g.dx)
    r, p, w = (np.asarray(arr) for arr in wig(jnp.outer(f, h), 1.0, 1.0))
    worst = 0.0
    for i_r, i_p in ((40, 60), (52, 70), (58, 64), (75, 50)):
        shift = int(round(r[i_r] / g.dx))                           # g(x - r) on the periodic grid
        amplitude = np.sum(np.conj(f) * np.exp(2j * p[i_p] * x) * np.roll(h, shift)) * g.dx
        worst = max(worst, abs(w[i_r, i_p] - abs(amplitude) ** 2 / np.pi))
    check("non-Gaussian product: max |W - direct formula|", worst, 1e-10)
    # r-marginal equals the density of x1 - x2 for an entangled state.
    phi = sn2b.gaussian(g, 0.0, 1.0)
    cat = sn2b.initial_states(phi, phi, 6.0, g)["anticorrelated"]
    r, p, w = (np.asarray(arr) for arr in wig(cat, 1.0, 1.0))
    rho = np.abs(np.asarray(cat)) ** 2
    idx = (np.arange(g.n)[:, None] - (np.arange(g.n) - g.n // 2)[None, :]) % g.n
    rho_r = np.take_along_axis(rho, idx, axis=1).sum(axis=0) * g.dx
    check("cat state: max |int W dp - rho_rel(r, r)|", np.max(np.abs(w.sum(axis=1) * dp - rho_r)), 1e-10)
    # Interference fringes between r = -6 and r = +6 make W_rel negative.
    check("cat state: max(min W + 0.05, 0)", max(w.min() + 0.05, 0.0), 1e-12)


def test_batching():
    """vmap gives the numbers of separate runs; run_batch time bookkeeping."""
    print("8. batching and bookkeeping")
    g = sn2b.make_grid(64, 40.0)
    phi = sn2b.gaussian(g, 0.0, 1.0)
    psi0 = sn2b.initial_states(phi, phi, 6.0, g)["product"]
    mus = jnp.array([1.0, 2.5])
    batch = sn2b.Phys(mus, jnp.ones(2), jnp.ones(2), jnp.ones(2), 0.5 * jnp.ones(2))
    out = sn2b.run_batch(g, jnp.stack([psi0, psi0]), batch, dt=0.02, t_max=4.0, record_dt=0.5, n_segments=4)
    check("time axis: t[k] - k*record_dt", float(np.max(np.abs(out["t"] - 0.5 * np.arange(9)))), 1e-12)
    check("snapshot times", float(np.max(np.abs(out["t_snap"] - np.arange(5.0)))), 1e-12)
    # Member 1 of the batch against a single uninterrupted run to t = 4.
    _, single = sn2b.make_evolver(g, 0.02, 25, 8)(psi0, sn2b.Phys(2.5, 1.0, 1.0, 1.0, 0.5))
    check("max |S_batch - S_single run|", float(np.max(np.abs(out["svn"][1, 1:] - np.asarray(single["svn"])))), 1e-10)
    check("t = 0 record of S_vN", float(out["svn"][1, 0]), 1e-10)


# Run every test in order, then report; exit status 1 if any check failed.
if __name__ == "__main__":
    t0 = time.time()
    for test in (test_convolution, test_reference_propagator, test_separation_definitions, test_short_time_growth,
                 test_ground_state, test_initial_states,
                 test_conservation_and_isospectrality, test_time_step_order, test_wigner, test_batching):
        test()
    print(f"done in {time.time() - t0:.0f} s; "
          + ("ALL CHECKS PASSED" if not FAILED else f"FAILED: {FAILED}"))
    sys.exit(1 if FAILED else 0)
