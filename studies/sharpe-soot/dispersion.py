"""Can two causal optical responses support the conditional counterexample?

Construct passive Lorentz dielectric functions with equal total valence
strength in a given phase across two scenarios. The oscillators, widths,
strength budgets and target optical range are constructed constraints,
not a retrieval. Energies and widths in eV, strengths in eV².
"""

import numpy as np
from scipy.constants import c, e, h
from spectra import _solve

from optics import index

HC = h * c / e * 1e9


def susceptibility(energy, resonances, gamma):
    """e^(-iwt) convention, all positive-energy losses nonnegative."""
    x = np.asarray(energy)[:, None]
    return 1.0 / (resonances**2 - x * x - 1j * x * gamma)


def fit(total, gamma, phase, soot, host, edge=None):
    """Fit a passive response to complex permittivity on a finite band."""
    wave = HC / np.linspace(HC / 1064, HC / 405, 81)
    eps = (
        np.full_like(wave, soot, dtype=complex)
        if phase == "core"
        else index(wave, host)
    ) ** 2
    if edge is not None:
        eps -= edge(HC / wave)
    centers = np.r_[
        np.linspace(0.05, 4.0, 80),
        np.arange(4.2, 9.0, 0.3),
        10.0,
        12.0,
        15.0,
        20.0,
        25.0,
        30.0,
    ]
    u = susceptibility(HC / wave, centers, gamma)
    mat = np.vstack([u.real, u.imag])
    target = np.r_[eps.real - 1, eps.imag]
    matrix = np.c_[np.vstack([mat, -mat]), -np.ones(2 * len(target))]
    ans = _solve(
        np.r_[np.zeros(len(centers)), 1.0],
        A_ub=matrix,
        b_ub=np.r_[target, -target],
        A_eq=np.r_[np.ones(len(centers)), 0][None, :],
        b_eq=[total],
    )
    if not ans.success:
        raise ValueError(ans.message)
    weights = ans.x[:-1]
    if weights.min() < -1e-8:
        raise ArithmeticError("Negative oscillator")
    keep = weights > 0
    np.testing.assert_allclose(weights[keep].sum(), total, atol=1e-7, rtol=1e-9)
    return centers[keep], weights[keep], ans.fun
