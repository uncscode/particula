"""Pair diffusion with continuum and kinetic Coulomb enhancements."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import native_real, seen_marks, unqualified
from particula.particles.properties import coulomb_enhancement
from particula.util.constants import BOLTZMANN_CONSTANT
from particula.util.reduced_quantity import get_reduced_self_broadcast
from particula.util.validate_inputs import validate_inputs

# Avoid division by very small kinetic factors for strong repulsion.
KINETIC_ENHANCE_MIN = 1e-80

_PAIR = "particle.coulomb.diffusive_knudsen.numpy"
_KINETIC = "particle.coulomb.kinetic.numpy"
_CONTINUUM = "particle.coulomb.continuum.numpy"
_USES = frozenset((_PAIR, _KINETIC, _CONTINUUM))
_validate = validate_inputs(
    {
        "particle_radius": "nonnegative",
        "particle_mass": "nonnegative",
        "friction_factor": "nonnegative",
    }
)


def _evaluate(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    friction_factor: Union[float, NDArray[np.float64]],
    coulomb_potential_ratio: Union[float, NDArray[np.float64]],
    temperature: float,
) -> tuple[
    Union[float, NDArray[np.float64]], Union[np.bool_, NDArray[np.bool_]]
]:
    """Return the numerical result and the mask already used for division."""
    # Calculate the pairwise sum of radii
    sum_of_radii: Union[float, NDArray[np.float64]]
    if isinstance(particle_radius, np.ndarray):
        sum_of_radii = particle_radius[:, np.newaxis] + particle_radius
    else:
        sum_of_radii = 2.0 * particle_radius

    # Calculate reduced mass
    reduced_mass: Union[float, NDArray[np.float64]]
    if isinstance(particle_mass, np.ndarray):
        reduced_mass = get_reduced_self_broadcast(particle_mass)
    else:
        reduced_mass = 0.5 * particle_mass

    # Calculate reduced friction factor
    reduced_friction_factor: Union[float, NDArray[np.float64]]
    if isinstance(friction_factor, np.ndarray):
        reduced_friction_factor = get_reduced_self_broadcast(friction_factor)
    else:
        reduced_friction_factor = 0.5 * friction_factor

    # Calculate the kinetic and continuum enhancements
    kinetic_enhance = coulomb_enhancement._kinetic(coulomb_potential_ratio)
    continuum_enhance = coulomb_enhancement._continuum(coulomb_potential_ratio)

    # Final calculation of diffusive Knudsen number
    numerator = (
        np.sqrt(temperature * BOLTZMANN_CONSTANT * reduced_mass)
        / reduced_friction_factor
    )
    # The cutoff selects an infinite denominator for strong repulsion.
    selected = kinetic_enhance >= KINETIC_ENHANCE_MIN
    denominator = np.divide(
        sum_of_radii * kinetic_enhance,
        continuum_enhance,
        out=np.full_like(sum_of_radii, np.inf, dtype=np.float64),
        where=selected,
    )
    return numerator / denominator, selected


# Mask the whole calculation, including pair reductions and NumPy diagnostics.
_isolated = unqualified(_evaluate)
_checked_callbacks = coulomb_enhancement._isolate_callbacks(_evaluate)


def _positive_quantity(value):
    """Require positive physical inputs and avoid fixed-width pair overflow."""
    if type(value) is np.ndarray:
        return value.ndim == 1 and value.dtype.kind == "f" and np.min(value) > 0
    return value > 0


def _observe(result, selected, radius, mass, friction, potential, temperature):
    """Publish only the dependencies that contributed to a usable result."""
    from particula.citations._collection import mark

    if not all(
        native_real(x)
        for x in (radius, mass, friction, potential, temperature, result)
    ):
        return
    if not (
        np.size(result)
        and np.ndim(temperature) == 0
        and temperature > 0
        and coulomb_enhancement._finite(temperature)
        and all(_positive_quantity(x) for x in (radius, mass, friction))
        and coulomb_enhancement._valid_limit(_KINETIC, potential)
        and coulomb_enhancement._valid_limit(_CONTINUUM, potential)
        and np.isfinite(np.max(result))
    ):
        return
    if not np.any(selected):
        mark(_KINETIC)
    elif np.min(result, where=selected, initial=np.inf) > 0:
        mark(_KINETIC)
        mark(_CONTINUUM)
        mark(_PAIR)


@_validate
def get_diffusive_knudsen_number(
    particle_radius: Union[float, NDArray[np.float64]],
    particle_mass: Union[float, NDArray[np.float64]],
    friction_factor: Union[float, NDArray[np.float64]],
    coulomb_potential_ratio: Union[float, NDArray[np.float64]] = 0.0,
    temperature: float = 298.15,
) -> Union[float, NDArray[np.float64]]:
    """Return the dimensionless diffusive Knudsen number of each pair.

    Kn_D = √(k_B T mᵣ) Γ_c / [fᵣ (rᵢ + rⱼ) Γ_k]. Both reduced mass
    and reduced friction use xᵣ = xᵢ xⱼ / (xᵢ + xⱼ). The continuum (Γ_c)
    and kinetic (Γ_k) factors equal one at neutrality. The gas mean
    free path used for the particle Knudsen number does not enter here.

    Args:
        particle_radius: Particle radii in m, scalar or length N.
        particle_mass: Mass per particle in kg, scalar or length N.
        friction_factor: Drag per unit relative speed in kg/s, scalar
            or length N. Physical pairs require positive radii, masses
            and friction.
        coulomb_potential_ratio: Supplied dimensionless potential Ψ,
            positive for attraction. Supply a scalar or a matrix of
            pair values. The default zero gives the neutral limit.
        temperature: Absolute temperature T in K, physically positive.

    Returns:
        Self-pair value for scalars or an N × N array for matching
        vectors. Pairs with Γ_k below 1e-80 use an infinite denominator
        and return zero for a finite numerator.

    Raises:
        ValueError: For negative radii, masses or friction, nonfinite
            values of these inputs or nonfinite potential.

    Examples:
        ```py
        from particula import particles
        particles.get_diffusive_knudsen_number(50e-9, 2e-18, 1e-11)
        # Approximately 0.1283 for two equal neutral particles.
        ```

    References:
        - Gopalakrishnan and Hogan (2012), accepted manuscript, Sec. II A,
          Eqs. (2a,b), (3b), (6b,d,e) and (8b).
          https://doi.org/10.1103/PhysRevE.85.026410
    """
    seen = seen_marks()
    if seen is None or (_USES <= seen and np.geterrcall() is None):
        return _evaluate(
            particle_radius,
            particle_mass,
            friction_factor,
            coulomb_potential_ratio,
            temperature,
        )[0]
    args = (
        particle_radius,
        particle_mass,
        friction_factor,
        coulomb_potential_ratio,
        temperature,
    )
    result, selected = _isolated(*args)
    _observe(result, selected, *args)
    return result


@_validate
def _unobserved_diffusive_knudsen(
    particle_radius,
    particle_mass,
    friction_factor,
    coulomb_potential_ratio=0.0,
    temperature=298.15,
):
    """Keep unqualified charged owners on the validated numerical path."""
    return _checked_callbacks(
        particle_radius,
        particle_mass,
        friction_factor,
        coulomb_potential_ratio,
        temperature,
    )[0]


def _unqualified_diffusive_knudsen(law):
    """Preserve dynamic strategy dispatch."""
    if law is get_diffusive_knudsen_number:
        return _unobserved_diffusive_knudsen
    return law
