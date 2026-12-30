"""Scavenging of growing clusters by a prescribed background aerosol.

See Cai et al. (2022), Eq. 3, https://doi.org/10.5194/acp-22-14571-2022
for the survival integral and Tuovinen et al. (2022), Eqs. 2–4,
https://doi.org/10.5194/acp-22-15071-2022 for the power-law solution.
"""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from particula._citation_guard import unqualified
from particula.dynamics.coagulation.brownian_kernel import (
    get_brownian_kernel_via_system_state,
)
from particula.dynamics.nucleation.nucleation_strategies import _positive_scalar
from particula.util.validate_inputs import (
    validate_finite,
    validate_nonnegative,
    validate_positive,
)

# Bound temporary square kernel matrices even for fine background grids.
_BLOCK_SIZE = 256


def _samples(
    values: ArrayLike, name: str, *, allow_zero: bool = False
) -> NDArray[np.float64]:
    """Check real scalar or vector data before any broadcasting."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or raw.ndim > 1 or not raw.size:
        raise ValueError(f"{name} must be a real scalar or nonempty 1D array")
    data = np.asarray(raw, dtype=np.float64)
    validate_finite(data, name)
    if allow_zero:
        validate_nonnegative(data, name)
    else:
        validate_positive(data, name)
    return data


def _grid(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Require at least one positive-width interval in diameter."""
    grid = _samples(values, name)
    if grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError(f"{name} needs at least two strictly increasing nodes")
    return grid


# A completed kernel block does not establish an accepted sink integral.
@unqualified
def get_brownian_coagulation_sink(
    probe_diameter: ArrayLike,
    background_diameter: ArrayLike,
    number_per_diameter: ArrayLike,
    *,
    particle_density: float,
    temperature: float,
    pressure: float,
) -> NDArray[np.float64]:
    """Return the Brownian loss frequency of each probe to the background.

    Integrate the unit-efficiency Brownian kernel [m³/s] times dN/dD over
    background diameter by the trapezoidal rule. Only probe–background pairs
    contribute. Collisions among new clusters are excluded. Both populations
    are spheres of the same material density. Use geometric diameters for
    both populations. Inputs are unchanged.

    Args:
        probe_diameter: Positive diameter [m], scalar or 1D array.
        background_diameter: Strictly increasing positive diameter nodes [m],
            1D with at least two entries.
        number_per_diameter: Nonnegative background number concentration per
            metre of diameter [m⁻³ m⁻¹], one value per background node.
        particle_density: Positive material density [kg/m³].
        temperature: Positive air temperature [K].
        pressure: Positive air pressure [Pa].

    Returns:
        Loss frequencies [s⁻¹] in probe order, a 1D array even for one probe.

    Raises:
        TypeError: If a material or air property is not a real scalar.
        ValueError: For invalid shapes, nonfinite values, invalid domains or
            a calculation outside the numerical range of the kernel.
    """
    probes = np.atleast_1d(_samples(probe_diameter, "probe_diameter"))
    background = _grid(background_diameter, "background_diameter")
    spectrum = _samples(
        number_per_diameter, "number_per_diameter", allow_zero=True
    )
    if spectrum.shape != background.shape:
        raise ValueError("number_per_diameter must match background_diameter")
    density = _positive_scalar(particle_density, "particle_density")
    temperature = _positive_scalar(temperature, "temperature")
    pressure = _positive_scalar(pressure, "pressure")

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            sink = _integrate_background(
                probes, background, spectrum, density, temperature, pressure
            )
    except ArithmeticError as error:
        raise ValueError("Brownian sink exceeds numerical limits") from error
    validate_finite(sink, "coagulation_sink")
    validate_nonnegative(sink, "coagulation_sink")
    return sink


def _integrate_background(
    probes: NDArray[np.float64],
    background: NDArray[np.float64],
    spectrum: NDArray[np.float64],
    density: float,
    temperature: float,
    pressure: float,
) -> NDArray[np.float64]:
    """Integrate only the probe–background block of each square kernel."""
    sink = np.zeros_like(probes)
    for i in range(0, probes.size, _BLOCK_SIZE):
        block = probes[i : i + _BLOCK_SIZE]
        # Adjacent blocks share one node, so each interval contributes once.
        for j in range(0, background.size - 1, _BLOCK_SIZE):
            nodes = slice(j, j + _BLOCK_SIZE + 1)
            radius = np.concatenate((block, background[nodes])) / 2
            kernel = np.asarray(
                get_brownian_kernel_via_system_state(
                    particle_radius=radius,
                    particle_mass=density * (4 * np.pi / 3) * radius**3,
                    temperature=temperature,
                    pressure=pressure,
                )
            )
            pairs = kernel[: block.size, block.size :]
            sink[i : i + block.size] += np.trapezoid(
                pairs * spectrum[nodes], background[nodes], axis=1
            )
    return sink


@unqualified
def get_nucleation_survival_probability(
    diameter: ArrayLike,
    coagulation_sink: ArrayLike,
    growth_rate: ArrayLike,
) -> float:
    """Calculate survival from the first to the last diameter sample.

    Return exp(-∫ CoagS/GR dD) for prescribed, time-independent loss and
    growth. Interpolate CoagS/GR as a power of diameter on each interval.
    Where either endpoint has zero sink, interpolate the ratio linearly in
    diameter instead. Use the same diameter convention for sink, growth
    and limits (geometric for get_brownian_coagulation_sink). The builder
    records mobility diameter separately. No extrapolation or strategy
    mutation occurs.

    Args:
        diameter: Strictly increasing positive diameters [m], 1D with at
            least two entries, including both integration limits.
        coagulation_sink: Nonnegative loss frequency [s⁻¹], scalar or one
            value per diameter.
        growth_rate: Positive diameter growth dD/dt [m/s], scalar or one
            value per diameter.

    Returns:
        Dimensionless probability in [0, 1], usable as a survival_factor.

    Raises:
        ValueError: For invalid shapes, nonfinite values or invalid domains.
    """
    grid = _grid(diameter, "diameter")
    sink = _samples(coagulation_sink, "coagulation_sink", allow_zero=True)
    growth = _samples(growth_rate, "growth_rate")
    for name, values in (("coagulation_sink", sink), ("growth_rate", growth)):
        if values.ndim and values.shape != grid.shape:
            raise ValueError(f"{name} must be scalar or match diameter")

    # Work in logs so even a ratio exceeding float64 can have a finite
    # integral over a narrow interval. A zero sink has log hazard -inf.
    sink = np.broadcast_to(sink, grid.shape)
    log_loss = np.full_like(grid, -np.inf)
    np.log(sink, where=sink > 0, out=log_loss)
    log_loss -= np.log(growth)
    width = np.diff(grid)
    positive = (sink[:-1] > 0) & (sink[1:] > 0)
    # With at most one nonzero endpoint the trapezoid is a triangle.
    log_area = (
        np.maximum(log_loss[:-1], log_loss[1:]) + np.log(width) - math.log(2)
    )

    # In log D the integrand H = D * CoagS / GR is exponential.
    # Its mean is max(H) * (1 - exp(-z)) / z, z = |Δ log H|.
    # The z=0 limit is constant H (CoagS/GR proportional to 1/D).
    log_h = np.log(grid) + log_loss
    left, right = log_h[:-1][positive], log_h[1:][positive]
    z = np.abs(right - left)
    factor = np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z > 0)
    with np.errstate(over="ignore", under="ignore"):
        log_step = np.log1p(width[positive] / grid[:-1][positive])
        log_step = np.where(
            np.isfinite(log_step), log_step, np.diff(np.log(grid))[positive]
        )
        log_area[positive] = np.maximum(left, right) + np.log(factor * log_step)
        return math.exp(-float(np.sum(np.exp(log_area))))
