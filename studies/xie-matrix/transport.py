"""Transport in a prescribed absorbing aerosol with a finite gas reservoir.

Particle and gas components are fractions of the initial total tracer inventory
per conserved diluent. The host follows the specified trajectory. Shells move
homologously with radius; no feedback from the tracer to host properties.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import particula as par
from scipy.constants import Avogadro
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from sheridan import scale


@dataclass
class Pathway:
    """Piecewise linear forcing in time. All diameters are physical."""

    t_k: np.ndarray
    oa: np.ndarray  # microgram / ambient m3
    pressure: np.ndarray  # hPa
    number_fraction: np.ndarray  # per ambient volume relative to start
    duration: float  # s

    def grid(
        self, intervals, diameter, alpha, diffusivity=1e-5, density=1300.0
    ):
        """Use Particula gas kinetic theory and transition-regime conductance."""
        nodes = np.linspace(0, 1, len(self.oa))
        mid = (np.arange(intervals) + 0.5) / intervals
        temp, oa, pressure, num = [
            np.interp(mid, nodes, col)
            for col in [self.t_k, self.oa, self.pressure, self.number_fraction]
        ]
        r0 = diameter * 0.5e-9
        radius = r0 * (oa / self.oa[0] / num) ** (1 / 3)
        number = num * self.oa[0] * 1e-9 / (density * (4 * np.pi / 3) * r0**3)
        gas_d = diffusivity * (temp / 298) ** 1.75 * 1013 / pressure
        speed = par.particles.get_mean_thermal_speed(
            particle_mass=0.16214 / Avogadro, temperature=temp
        )
        kn = par.particles.get_knudsen_number(
            mean_free_path=3 * gas_d / speed, particle_radius=radius
        )
        transition = par.particles.get_vapor_transition_correction(
            knudsen_number=kn, mass_accommodation=alpha
        )
        k = par.dynamics.get_first_order_mass_transport_k(
            particle_radius=radius,
            vapor_transition=transition,
            diffusion_coefficient=gas_d,
        )
        return temp, oa, radius, number * k


def traverse(bins, duration=3600.0, oa_factor=1.0):
    """Sheridan-shaped thought experiment, with equal times between states."""
    temp = bins["t_k"].to_numpy()
    pressure = bins["pressure_hpa"].to_numpy()
    number = bins["co_excess_ug_sm3"].to_numpy() * pressure / temp
    return Pathway(
        temp,
        bins["oa_ug_m3"].to_numpy() * oa_factor,
        pressure,
        number / number[0],
        duration,
    )


def operator(n, radius, d_bulk, q, sink, gas_loss=0.0):
    """Exact propagator ingredients for a frozen tridiagonal exchange network.

    The last compartment is gas. Shell interfaces carry Fickian fluxes.
    For unit inventory, flux into the gas is
    k (q p_last/w_last - g) after eliminating the un-stored surface.
    """
    weights, conductance = radial(n, radius, d_bulk, q, sink)
    return diagonalize(np.r_[weights, q], conductance, gas_loss, -1)


def radial(n, radius, d_bulk, q, sink, power=1.0):
    """Shell volume fractions and diffusive conductances, surface last."""
    faces = 1 - (1 - np.arange(n + 1) / n) ** power
    weights = np.diff(faces**3)
    if n == 1:
        conductance = np.array([sink * q])
    else:
        g = 3 * d_bulk / radius**2
        centers = 0.5 * (faces[1:] + faces[:-1])
        interior = g * faces[1:-1] ** 2 / np.diff(centers)
        outer = 1 / (1 / (sink * q) + (1 - centers[-1]) / g)
        conductance = np.r_[interior, outer]
    return weights, conductance


def diagonalize(capacity, conductance, gas_loss, gas):
    """Symmetrize a chain using its loss-free stationary masses."""
    main = -(np.r_[0.0, conductance] + np.r_[conductance, 0.0]) / capacity
    off = conductance / np.sqrt(capacity[1:] * capacity[:-1])
    main[gas] -= gas_loss
    vals, vecs = eigh_tridiagonal(main, off, lapack_driver="stemr")
    if gas_loss:
        assert vals[-1] < 0
        return np.sqrt(capacity), vals, vecs
    assert abs(vals[-1]) < max(1, abs(vals[0])) * 1e-12 and vals[-2] < 0
    vals[-1] = 0.0
    return np.sqrt(capacity), vals, vecs


def evolve(state, dt, system):
    """Apply the fixed-coefficient exponential for one or many durations."""
    root, values, vectors = system
    amps = vectors.T @ (state / root)
    return (
        (np.exp(np.asarray(dt)[..., None] * values) * amps) @ vectors.T
    ) * root


def run(
    path,
    c,
    h,
    diameter=200.0,
    alpha=1.0,
    d_bulk=None,
    n=24,
    steps=120,
    start_fraction=None,
    diffusivity=1e-5,
    density=1300.0,
    activation=0.0,
    loss=0.0,
):
    """Follow a finite inventory using midpoint-frozen exchange rates.

    An optional first-order gas loss (s^-1) removes tracer from the parcel.
    """
    temp, oa, radius, sink = path.grid(
        steps, diameter, alpha, diffusivity, density
    )
    q = c * scale(temp, h) / oa
    if start_fraction is None:
        start_fraction = 1 / (1 + c * scale(path.t_k[0], h) / path.oa[0])
    n = 1 if d_bulk is None else n
    state = np.r_[
        np.diff(np.linspace(0, 1, n + 1) ** 3) * start_fraction,
        1 - start_fraction,
    ]
    dt = path.duration / steps
    history = [(0.0, start_fraction, 1 - start_fraction, 0.0)]
    lost = 0.0
    for i in range(steps):
        if loss:
            removal = state[-1] * (-np.expm1(-loss * dt / 2))
            state[-1] -= removal
            lost += removal
        if d_bulk is None:
            target = state.sum() / (1 + q[i])
            delta = (target - state[0]) * (
                -np.expm1(-dt * sink[i] * (1 + q[i]))
            )
            state += np.array([delta, -delta])
        else:
            db = d_bulk * np.exp(
                activation * 1000 / 8.3145 * (1 / 298 - 1 / temp[i])
            )
            state = evolve(state, dt, operator(n, radius[i], db, q[i], sink[i]))
        if loss:
            removal = state[-1] * (-np.expm1(-loss * dt / 2))
            state[-1] -= removal
            lost += removal
        assert np.isfinite(state).all() and state.min() > -1e-12
        history.append(((i + 1) * dt, state[:-1].sum(), state[-1], lost))
    hist = np.array(history)
    assert np.max(abs(hist[:, 1:].sum(axis=1) - 1)) < 1e-7
    return hist


def retention(hist):
    return hist[-1, 1] / hist[0, 1]


def match_diffusion(path, c, h, target, **kwargs):
    """Find a conditional bulk diffusivity, without treating it as measured."""

    def residual(log_d):
        return retention(run(path, c, h, d_bulk=10**log_d, **kwargs)) - target

    return 10 ** brentq(residual, -23.0, -15.0, xtol=1e-7)
