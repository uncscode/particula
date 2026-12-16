"""Private unit-efficiency Brownian law for a single resolved box.

The reciprocal Fuchs kernel is the sum of reciprocal diffusion and
ballistic limits (Seinfeld and Pandis, 2016, Table 13.1). Both limits
increase with the relevant positive transport properties. Substituting
group maxima therefore bounds every cross-slot kernel in that group pair.
Only admission uses groups. Sampling always permutes the entire box.
"""

from typing import Literal

import numpy as np

from particula.dynamics.coagulation._statistical_size_first import (
    _get_pair_kernel,
)
from particula.dynamics.coagulation.brownian_kernel import (
    _get_brownian_transport,
)
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.extension_fields import ExtensionFields
from particula.particles.particle_data import ParticleData

_GROUPS = 16
_Certificate = Literal["global", "grouped"]
_Properties = tuple[sd._Values, sd._Values, sd._Values, sd._Values]


def _radius_groups(radius: sd._Values) -> sd._Indices:
    """Partition active radii [m] on a log scale, including the right edge."""
    log_radius = np.log(radius)
    span = np.ptp(log_radius)
    if not span:
        return np.zeros(radius.size, dtype=np.intp)
    position = (log_radius - log_radius.min()) / span
    return np.minimum((_GROUPS * position).astype(np.intp), _GROUPS - 1)


def _kernel(
    properties: _Properties, left: sd._Indices, right: sd._Indices
) -> sd._Values:
    """Evaluate the Fuchs kernel [m³/s] only at the requested indices."""
    with np.errstate(all="raise"):
        values = _get_pair_kernel(properties, left, right)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("unrepresentable Brownian kernel")
    return values


def _bounds(
    properties: _Properties, weights: sd._Values, certificate: _Certificate
) -> tuple[sd._Values, sd._Values]:
    """Return paired kernel and count maxima, excluding impossible matches."""
    if certificate == "global":
        groups = np.zeros(len(weights), dtype=np.intp)
    else:
        groups = _radius_groups(properties[0])
    sizes = np.bincount(groups)
    left, right = np.triu_indices(len(sizes))
    possible = (
        (sizes[left] > 0)
        & (sizes[right] > 0)
        & ((left != right) | (sizes[left] >= 2))
    )
    left, right = left[possible], right[possible]

    def maxima(values: sd._Values) -> sd._Values:
        result = np.zeros(len(sizes))
        np.maximum.at(result, groups, values)
        return result

    radius, diffusion, distance, speed = properties
    upper = _kernel(
        (maxima(radius), maxima(diffusion), maxima(distance), maxima(speed)),
        left,
        right,
    )
    # Pad both evaluations of the positive sum/product/reciprocal chains
    # (fewer than 16 roundings each, including hypot). Round outward again.
    with np.errstate(over="raise"):
        upper = np.nextafter(upper * (1 + 32 * np.finfo(float).eps), np.inf)
    counts = maxima(weights)
    return upper, np.maximum(counts[left], counts[right])


def _prepare(
    particle: ParticleData,
    active: sd._Indices,
    temperature: float,
    pressure: float,
    certificate: _Certificate,
) -> sd._PairLaw:
    """Freeze active transport once for both admission and selected pairs."""
    radius = particle.radii[0, active]
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        diffusion, distance, speed = _get_brownian_transport(
            radius, particle.total_mass[0, active], temperature, pressure
        )
    properties = radius, diffusion, np.abs(distance), speed
    if (
        not all(np.isfinite(x).all() for x in properties)
        or np.any(diffusion <= 0)
        or np.any(speed <= 0)
    ):
        raise ValueError("unrepresentable Brownian transport")
    kernels, counts = _bounds(
        properties, particle.population[0, active], certificate
    )
    # The matching uses native slot IDs, including gaps between active slots.
    index = np.full(particle.population.shape[1], -1, dtype=np.intp)
    index[active] = np.arange(active.size)

    def selected(left: sd._Indices, right: sd._Indices) -> sd._Values:
        i, j = index[left], index[right]
        if np.any((i < 0) | (j < 0)):
            raise ValueError("inactive Brownian pair")
        return _kernel(properties, i, j)

    return sd._PairLaw(selected, kernels, counts)


def _propose_brownian(
    particle: ParticleData,
    *,
    temperature: float,
    pressure: float,
    h: float,
    rng: np.random.Generator,
    certificate: _Certificate,
    ceiling: float,
    allow_passive_charge: bool = False,
    extension_fields: ExtensionFields | None = None,
) -> sd._Proposal:
    """Propose one detached Brownian pass using the private matching law.

    Args:
        particle: One resolved box with integral counts and kg per member.
        temperature: Air temperature [K].
        pressure: Air pressure [Pa].
        h: Fixed nonnegative duration [s].
        rng: Generator advanced only on successful nonzero work.
        certificate: Global maxima ("global") or log-radius groups ("grouped").
        ceiling: Probability upper limit in (0, 1] for this experiment.
        allow_passive_charge: Permit signed charge without electrostatics.
        extension_fields: Owning box extension fields, if present.

    Returns:
        Detached proposed state and diagnostics for the same frozen pass.

    Raises:
        TypeError: Unsupported state, controls or generator.
        ValueError: Invalid state, certificate, probability or resolution.
        ArithmeticError: Unrepresentable arithmetic or failed conservation.
    """
    if not isinstance(certificate, str) or certificate not in (
        "global",
        "grouped",
    ):
        raise ValueError("expected global or grouped certificate")

    def prepare(box, active, temperature, pressure):
        return _prepare(box, active, temperature, pressure, certificate)

    return sd._run_pass(
        particle,
        temperature,
        pressure,
        h,
        rng,
        prepare,
        ceiling,
        allow_passive_charge,
        extension_fields,
    )
