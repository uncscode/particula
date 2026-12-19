"""Search for failures of proposed vapor controls in ideal mixtures.

These random inputs are stress cases, not a distribution of real aerosols.
Each row has one dry seed and three mobile constituents. No reactions.
"""

from dataclasses import dataclass

import numpy as np
import particula as par
from heating import RHO, T_REF, T_ROOM
from scipy.constants import R


@dataclass
class Mixtures:
    """Column 0 of molar masses is the stable seed."""

    seed: np.ndarray
    amounts: np.ndarray
    molar: np.ndarray
    accommodation: np.ndarray
    diffusion: np.ndarray
    tension: np.ndarray
    enthalpy: np.ndarray
    saturation: np.ndarray


def samples(n):
    """Half the cases deliberately favor rapid vapor return."""
    rng = np.random.default_rng(127832)
    shape = (n, 3)
    seed = rng.uniform(0.10, 0.55, (n, 1))
    amounts = (1 - seed) * rng.dirichlet([0.5, 0.5, 0.5], size=n)
    molar = rng.uniform(0.11, 0.22, (n, 4))
    alpha = 10 ** rng.uniform(-2.0, 0.0, shape)
    alpha[n // 2 :] = rng.uniform(0.6, 1.0, (n - n // 2, 3))
    diffusion = rng.uniform(2e-6, 9e-6, shape)
    tension = rng.uniform(0.01, 0.05, (n, 1))
    enthalpy = rng.uniform(40000.0, 140000.0, shape)
    sat = 10 ** rng.uniform(-8.3, -5.0, shape)
    return Mixtures(
        seed, amounts, molar, alpha, diffusion, tension, enthalpy, sat
    )


def trajectory(
    data,
    diameter,
    loading,
    steps,
    schedule,
    *,
    gas_loss=0.0,
    strip=0.0,
):
    """Integrate reversible exchange at predicted midpoint coefficients.

    Split gas loss into two half steps around each exchange. Remove
    a specified fraction of the vapor at the start of cooling.
    """
    seed = data.seed
    p = data.amounts.copy()
    pool = p.copy()
    r0 = diameter * 5e-10
    m0 = RHO * 4 * np.pi * r0**3 / 3
    alpha = data.accommodation
    molar = data.molar[:, 1:]
    kelvin = par.particles.get_kelvin_radius(data.tension, RHO, molar, T_ROOM)
    assert np.max(kelvin) < 8e-9
    load = loading * 1e-9

    def advance(start, estimate, temp, seconds):
        mass = seed + estimate.sum(axis=1, keepdims=True)
        moles = seed / data.molar[:, :1] + (estimate / molar).sum(
            axis=1, keepdims=True
        )
        r = r0 * np.cbrt(mass)
        d = data.diffusion * (temp / T_ROOM) ** 1.75
        speed = np.sqrt(8 * R * temp / (np.pi * molar))
        # Use independent elementwise calls. A two-axis transition array
        # selects a particle-by-species broadcast in the Particula API.
        radii = np.broadcast_to(r, d.shape).ravel()
        kn = par.particles.get_knudsen_number((3 * d / speed).ravel(), radii)
        beta = par.particles.get_vapor_transition_correction(kn, alpha.ravel())
        transport = par.dynamics.get_first_order_mass_transport_k(
            radii, beta, d.ravel()
        )
        assert transport.shape == radii.shape
        k = transport.reshape(d.shape) / m0
        cstar = (
            data.saturation
            * T_REF
            / temp
            * np.exp(
                data.enthalpy / R * (1 / T_REF - 1 / temp)
                + kelvin * T_ROOM / (temp * r)
            )
        )
        evaporation = k * cstar / (molar * moles)
        uptake = k * load * T_ROOM / temp
        total = evaporation + uptake
        return start + (pool * (uptake / total) - start) * (
            -np.expm1(-seconds * total)
        )

    for i, (lo, hi, span) in enumerate(schedule):
        if i == 2:
            pool -= strip * (pool - p)
        if span == 0:
            continue
        grid = np.linspace(0.0, 1.0, steps + 1)
        mesh = 1 - (1 - grid) ** 2 if hi > lo else grid**2
        for u, v in zip(mesh[:-1], mesh[1:], strict=True):
            t = lo + (hi - lo) * (u + v) / 2
            dt = (v - u) * span
            if gas_loss:
                fraction = -np.expm1(-gas_loss * dt / 2)
                pool -= (pool - p) * fraction
            mid = advance(p, p, t, dt / 2)
            p = advance(p, mid, t, dt)
            if gas_loss:
                pool -= (pool - p) * fraction
        assert np.min(p) >= -1e-12 and np.max(p - pool) < 1e-12
    return seed[:, 0] + p.sum(axis=1)
