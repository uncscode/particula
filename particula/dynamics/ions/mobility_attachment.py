"""Coulomb transport approximation with independently specified ion mobility.

Low-field, constant collision-cross-section scaling gives Z proportional to
sqrt(T)/P (Mason--Schamp with ideal-gas number density). This is not LF2013:
image forces, hydration and three-body trapping are omitted. The transition
fit uses Gopalakrishnan and Hogan (2011), Eq. (14),
https://doi.org/10.1080/02786826.2011.601775, with the Coulomb limits and
scaling in their 2012 paper, https://doi.org/10.1103/PhysRevE.85.026410.
Stow et al., Eq. (1), https://doi.org/10.1021/acs.analchem.7b01729,
gives the low-field relation used to scale the supplied mobility.
"""

import warnings

import numpy as np

from particula import gas, particles
from particula._citation_guard import native_real, seen_marks, unqualified
from particula.citations._collection import mark
from particula.dynamics.coagulation.charged_dimensionless_kernel import (
    get_dimensional_kernel,
    get_hard_sphere_kernel,
)
from particula.gas.properties.dynamic_viscosity import (
    _DEFAULT_USES as _AIR_VISCOSITY,
)
from particula.gas.properties.dynamic_viscosity import _unqualified_law
from particula.particles.properties.coulomb_enhancement import (
    _unqualified_coulomb,
)
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
    GAS_CONSTANT,
    MOLECULAR_WEIGHT_AIR,
)


def _laws():
    """Identify the dynamic dependencies of the native approximation."""
    return (
        gas.get_dynamic_viscosity,
        particles.get_cunningham_slip_correction,
        particles.get_coulomb_kinetic_limit,
        particles.get_coulomb_continuum_limit,
        get_hard_sphere_kernel,
        get_dimensional_kernel,
    )


_NATIVE_LAWS = _laws()
_TRANSPORT = _AIR_VISCOSITY | {
    "ion.attachment.mobility.numpy",
    "gas.mean_free_path",
    "gas.mean_free_path.air_molar_mass",
    "particle.transport.knudsen",
    "particle.transport.slip.numpy",
    "particle.transport.friction",
    "particle.coulomb.continuum",
    "particle.coulomb.diffusive_knudsen",
    "coagulation.charged.hard_sphere",
    "coagulation.charged.dimensional",
}


def get_ion_attachment_coefficient_via_mobility(
    radius,
    mass,
    charge,
    temperature,
    pressure,
    ion_mass,
    ion_mobility,
    ion_sign,
    ion_radius=0.25e-9,
):
    """Return broadcast ion-aerosol attachment coefficients [m^3/s].

    Args:
        radius: Aerosol volume-equivalent radius [m].
        mass: Aerosol total mass [kg].
        charge: Integer aerosol charge [elementary charges].
        temperature: Gas temperature [K].
        pressure: Air pressure [Pa].
        ion_mass: Singly charged ion mass [kg].
        ion_mobility: Mobility at 298.15 K, 101325 Pa [m^2/(V s)].
        ion_sign: +1 or -1.
        ion_radius: Ion contact radius [m], independent of mobility.

    Coulomb potential ratios are clipped to [-200, 200], and kinetic
    enhancement below 1e-80 is treated as zero, matching device guards.

    Returns:
        Broadcast nonnegative attachment coefficient array [m^3/s].

    Raises:
        ValueError: For invalid inputs or unrepresentable rates.
    """
    inputs = (
        radius,
        mass,
        charge,
        temperature,
        pressure,
        ion_mass,
        ion_mobility,
        ion_sign,
        ion_radius,
    )
    rate, kinetic = _evaluate(*inputs)
    if seen_marks() is not None and rate.size and _native(inputs):
        mark("particle.coulomb.potential")
        mark("particle.coulomb.kinetic")
        if np.any(kinetic < 1e-80):
            mark("coagulation.charged.cutoff")
        if np.any(rate > 0):
            for scope in _TRANSPORT:
                mark(scope)
    return rate


def _safe_pair(left, right, *, product=False):
    """Bound integer sums and products before floating-point promotion."""
    dtype = np.result_type(np.asarray(left), np.asarray(right))
    if dtype.kind not in "iu":
        return True
    a, b = int(np.max(left)), int(np.max(right))
    limit = int(np.iinfo(dtype).max)
    return a + b <= limit and (not product or a * b <= limit)


def _native(inputs):
    """Withhold method claims for overloaded or replaced transport laws."""
    # NumPy adds Boolean arrays by logical OR, even for physical quantities.
    if not all(
        native_real(x) and np.asarray(x).dtype.kind != "b" for x in inputs
    ):
        return False
    if not _safe_pair(inputs[0], inputs[8]) or not _safe_pair(
        inputs[1], inputs[5], product=True
    ):
        return False
    # The potential negates q before floating-point promotion. An unsigned
    # charge or the most negative signed integer can wrap in that operation.
    charge = np.asarray(inputs[2])
    if charge.dtype.kind == "u" or (
        charge.dtype.kind == "i"
        and np.any(charge == np.iinfo(charge.dtype).min)
    ):
        return False
    return all(
        law is original
        for law, original in zip(_laws(), _NATIVE_LAWS, strict=True)
    )


@unqualified
def _evaluate(*inputs):
    """Isolate intermediate slip and discarded transport from observation."""
    values = np.broadcast_arrays(*inputs)
    r, m, q, t, p, mi, z, sign, ri = values
    if (
        any(np.any(~np.isfinite(v)) for v in values)
        or any(np.any(v <= 0) for v in (r, m, t, p, mi, z, ri))
        or np.any(np.abs(sign) != 1)
        or np.any(q != np.round(q))
    ):
        raise ValueError("invalid mobility attachment inputs")
    viscosity = _unqualified_law(gas.get_dynamic_viscosity)(t)
    mean_free_path = (2 * viscosity / p) / np.sqrt(
        8 * MOLECULAR_WEIGHT_AIR / (np.pi * GAS_CONSTANT * t)
    )
    slip = particles.get_cunningham_slip_correction(mean_free_path / r)
    friction = 6 * np.pi * viscosity * r / slip
    ion_friction = ELEMENTARY_CHARGE_VALUE / (
        z * np.sqrt(t / 298.15) * 101325 / p
    )
    reduced_friction = friction * ion_friction / (friction + ion_friction)
    reduced_mass = m * mi / (m + mi)
    radius_sum = r + ri
    phi = np.clip(
        -q
        * sign
        * ELEMENTARY_CHARGE_VALUE**2
        / (
            4
            * np.pi
            * ELECTRIC_PERMITTIVITY
            * radius_sum
            * BOLTZMANN_CONSTANT
            * t
        ),
        -200,
        200,
    )
    kinetic = _unqualified_coulomb(particles.get_coulomb_kinetic_limit)(phi)
    continuum = _unqualified_coulomb(particles.get_coulomb_continuum_limit)(phi)
    kn = (
        np.sqrt(BOLTZMANN_CONSTANT * t * reduced_mass)
        / (reduced_friction * radius_sum)
        * continuum
        / kinetic
    )
    rate = get_dimensional_kernel(
        get_hard_sphere_kernel(kn),
        phi,
        radius_sum,
        reduced_mass,
        reduced_friction,
    )
    rate = np.where(kinetic < 1e-80, 0, rate)
    if np.any(~np.isfinite(rate)) or np.any(rate < 0):
        raise ValueError("unrepresentable mobility attachment rate")
    return rate, kinetic


def mobility_attachment(
    radius,
    mass,
    charge,
    temperature,
    pressure,
    ion_mass,
    ion_mobility,
    ion_sign,
    ion_radius=0.25e-9,
):
    """Deprecated alias for the mobility-based attachment coefficient.

    Use ``get_ion_attachment_coefficient_via_mobility``.
    """
    warnings.warn(
        "mobility_attachment is deprecated. "
        "Use get_ion_attachment_coefficient_via_mobility instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return get_ion_attachment_coefficient_via_mobility(
        radius,
        mass,
        charge,
        temperature,
        pressure,
        ion_mass,
        ion_mobility,
        ion_sign,
        ion_radius,
    )
