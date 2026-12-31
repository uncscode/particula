"""Signed Coulomb contact energy and its two limiting collision factors."""

from functools import wraps
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import (
    call_unobserved,
    native_real,
    seen_marks,
    unqualified,
)
from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
)
from particula.util.machine_limit import get_safe_exp
from particula.util.validate_inputs import (
    validate_finite,
    validate_inputs,
    validate_nonnegative,
)

_POTENTIAL = "particle.coulomb.potential.numpy"
_KINETIC = "particle.coulomb.kinetic.numpy"


def _finite(value):
    """Check both signs without allocating a pair-sized boolean array."""
    if type(value) is int:
        return True
    return np.isfinite(np.min(value)) and np.isfinite(np.max(value))


def _valid_contact(
    particle_radius, charge=0, temperature=298.15, ratio_lower_limit=-200
):
    """Exclude singular contacts and integer wrap before float conversion."""
    # Self pairs bound every sum and product. Widen only the extrema to
    # Python integers, before negating, squaring or doubling them.
    radius_dtype = np.asarray(particle_radius).dtype
    if radius_dtype.kind in "iu":
        if 2 * int(np.max(particle_radius)) > np.iinfo(radius_dtype).max:
            return False
    charge_dtype = np.asarray(charge).dtype
    if charge_dtype.kind in "iu":
        largest = max(-int(np.min(charge)), int(np.max(charge)))
        if largest**2 > np.iinfo(charge_dtype).max:
            return False
    return (
        np.min(particle_radius) > 0
        and np.min(temperature) > 0
        and _finite(temperature)
        and _finite(charge)
        and _finite(ratio_lower_limit)
    )


def _valid_limit(scope, coulomb_potential):
    """Check the integer operation that precedes the floating-point limit."""
    if type(coulomb_potential) in (int, float):
        return True
    dtype = coulomb_potential.dtype
    if dtype.kind not in "iu":
        return True
    if scope == _KINETIC:
        return np.max(coulomb_potential) < np.iinfo(dtype).max
    return np.min(coulomb_potential) > np.iinfo(dtype).min


def _invoke(checked, args, kwargs):
    """Leave argument binding and error messages to the original validator."""
    return checked(*args, **kwargs)


def _observed_query(scope, checked, args, kwargs):
    """Isolate validation, arithmetic and any nested calls until success."""
    from particula.citations._collection import _current, mark, suppress

    if _current() is None:
        return call_unobserved(_invoke, checked, args, kwargs)
    with suppress():
        result = call_unobserved(_invoke, checked, args, kwargs)
    if (
        all(type(key) is str for key in kwargs)
        and all(native_real(value) for value in args)
        and all(native_real(value) for value in kwargs.values())
        and native_real(result)
        and np.size(result)
        and _finite(result)
        and (
            _valid_contact(*args, **kwargs)
            if scope == _POTENTIAL
            else _valid_limit(scope, *args, **kwargs)
        )
    ):
        mark(scope)
    return result


def _coulomb_query(scope):
    """Observe independent queries, leaving validated owner calls available."""

    def decorate(checked):
        calculate = checked.__wrapped__

        @wraps(checked)
        def wrapped(*args, **kwargs):
            seen = seen_marks()
            # Only bypass isolation where no NumPy error callback can fire.
            # exp(±700) stays normal in float64. For contact, the bounds
            # keep charge products in int64 and nonzero intermediates normal.
            if (
                scope != _POTENTIAL
                and not kwargs
                and len(args) == 1
                and type(args[0]) is float
                and -700.0 <= args[0] <= 700.0
            ):
                validate_finite(args[0], "coulomb_potential")
                result = calculate(args[0])
            elif (
                scope == _POTENTIAL
                and not kwargs
                and len(args) in (1, 3)
                and type(args[0]) is float
                and 1e-100 <= args[0] <= 1e100
                and (
                    len(args) == 1
                    or (
                        type(args[1]) is int
                        and -(2**31) <= args[1] < 2**31
                        and type(args[2]) is float
                        and 1e-100 <= args[2] <= 1e100
                    )
                )
            ):
                validate_nonnegative(args[0], "particle_radius")
                validate_finite(args[0], "particle_radius")
                result = calculate(*args)
            else:
                if seen is None:
                    return checked(*args, **kwargs)
                return _observed_query(scope, checked, args, kwargs)

            if seen is not None and scope not in seen:
                from particula.citations._collection import mark

                mark(scope)
            return result

        return wrapped

    return decorate


@_coulomb_query(_POTENTIAL)
@validate_inputs(
    {"particle_radius": "nonnegative"},
)
def get_coulomb_enhancement_ratio(
    particle_radius: Union[float, NDArray[np.float64]],
    charge: Union[int, NDArray[np.float64]] = 0,
    temperature: float = 298.15,
    ratio_lower_limit: float = -200,
) -> Union[float, NDArray[np.float64]]:
    """Return minus the Coulomb contact energy divided by thermal energy.

    Before clipping, Ψ = −zᵢzⱼe² / [4πε(rᵢ + rⱼ)k_B T]. Opposite signs
    give positive Ψ, like signs give negative Ψ and a neutral partner
    gives zero. The fixed gas permittivity ε = 1.000530569 ε₀ (F/m)
    uses the air value at 296.15 K, 101325 Pa and 40% relative humidity.
    Changing T changes the thermal energy only.

    Args:
        particle_radius: Nonnegative radius in m or vector of radii.
            A physical contact requires positive separation.
        charge: Signed charge number z in units of elementary charge e.
            Supply a matching vector for a radius vector.
        temperature: Gas temperature T in K, physically positive.
        ratio_lower_limit: Numerical floor on Ψ, default −200. The upper
            bound is the largest finite float64.

    Returns:
        Dimensionless self-pair value for scalars or symmetric pair matrix
        for matching vectors.

    Raises:
        ValueError: For negative or nonfinite radii.

    Examples:
        ```py
        import numpy as np
        from particula import particles
        particles.get_coulomb_enhancement_ratio(
            particle_radius=np.array([1e-7, 2e-7]), charge=np.array([1, -1])
        )
        ```

    References:
        - Gopalakrishnan and Hogan (2012), accepted manuscript, Eq. (6f).
          https://doi.org/10.1103/PhysRevE.85.026410
        - Cular, SAND2014-20536PE, slide 17.
          https://www.osti.gov/servlets/purl/1504063#page=17
    """
    if isinstance(particle_radius, np.ndarray):
        # square matrix of radius
        particle_radius = np.array(particle_radius)
        particle_radius = np.tile(particle_radius, (len(particle_radius), 1))
        # square matrix of charge
        charge = np.array(charge)
        charge = np.tile(charge, (len(charge), 1))

    numerator = (
        -1 * charge * np.transpose(charge) * (ELEMENTARY_CHARGE_VALUE**2)
    )
    denominator = (
        4
        * np.pi
        * ELECTRIC_PERMITTIVITY
        * (particle_radius + np.transpose(particle_radius))
    )
    coulomb_potential_ratio = numerator / (
        denominator * BOLTZMANN_CONSTANT * temperature
    )
    return np.clip(
        coulomb_potential_ratio, ratio_lower_limit, np.finfo(np.float64).max
    )


@_coulomb_query(_KINETIC)
@validate_inputs(
    {"coulomb_potential": "finite"},
)
def get_coulomb_kinetic_limit(
    coulomb_potential: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Return the free molecular enhancement for a supplied potential.

    The factor is 1 + Ψ for attraction, exp(Ψ) for repulsion and one
    at neutrality. The exponential argument is capped at the logarithm
    of the largest finite float64. Strong repulsion can underflow to zero.

    Args:
        coulomb_potential: Finite dimensionless Ψ, positive for attraction.

    Returns:
        Dimensionless NumPy array with the input shape, including a
        zero-dimensional array for scalar input.

    Raises:
        ValueError: For nonfinite potential.

    Examples:
        ```py
        from particula import particles
        particles.get_coulomb_kinetic_limit(0.5)  # 1.5
        ```

    References:
        - Gopalakrishnan and Hogan (2012), accepted manuscript,
          Eqs. (6d) and (6e). https://doi.org/10.1103/PhysRevE.85.026410
    """
    return np.where(
        coulomb_potential >= 0,
        1 + coulomb_potential,
        get_safe_exp(coulomb_potential),
    )


@_coulomb_query("particle.coulomb.continuum.numpy")
@validate_inputs(
    {"coulomb_potential": "finite"},
)
def get_coulomb_continuum_limit(
    coulomb_potential: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Return the continuum enhancement for a supplied potential.

    The factor is Ψ / [1 − exp(−Ψ)], with limit one at neutrality.
    Using `expm1` preserves the small denominator near zero. The exponential
    argument is capped at the logarithm of the largest finite float64.

    Args:
        coulomb_potential: Finite dimensionless Ψ, positive for attraction.

    Returns:
        Dimensionless NumPy array with the input shape, including a
        zero-dimensional array for scalar input.

    Raises:
        ValueError: For nonfinite potential.

    Examples:
        ```py
        from particula import particles
        particles.get_coulomb_continuum_limit(0.0)  # 1.0
        ```

    References:
        - Gopalakrishnan and Hogan (2012), accepted manuscript, Eq. (6b).
          https://doi.org/10.1103/PhysRevE.85.026410
    """
    exponent = np.asarray(-1 * coulomb_potential, dtype=np.float64)
    limits = np.finfo(np.float64)
    # Subnormal Ψ gives a factor that rounds to one. Passing it to libm
    # expm1 can trigger an underflow callback on the scalar citation path.
    exponent = np.where(np.abs(exponent) < limits.tiny, 0.0, exponent)
    denominator = -np.expm1(np.minimum(exponent, np.log(limits.max)))
    return np.divide(
        coulomb_potential,
        denominator,
        out=np.ones_like(denominator),
        where=denominator != 0,
    )


def _isolate_callbacks(calculate):
    """Keep NumPy callbacks and Python warning handlers out of capture."""
    return unqualified(calculate)


def _validated_limit(query):
    """Keep the original finite check without rebinding array arguments."""
    checked = query.__wrapped__
    calculate = checked.__wrapped__

    def limit(coulomb_potential):
        # The validator normalizes singletons and non-array inputs.
        if type(coulomb_potential) is np.ndarray and coulomb_potential.size > 1:
            validate_finite(coulomb_potential, "coulomb_potential")
            return calculate(coulomb_potential)
        return checked(coulomb_potential)

    return limit


# These owners have no reviewed boundary for accepting Coulomb uses yet.
_unobserved_potential = _isolate_callbacks(
    get_coulomb_enhancement_ratio.__wrapped__
)
_kinetic = _validated_limit(get_coulomb_kinetic_limit)
_continuum = _validated_limit(get_coulomb_continuum_limit)
_unobserved_kinetic = _isolate_callbacks(_kinetic)
_unobserved_continuum = _isolate_callbacks(_continuum)


def _unqualified_coulomb(law):
    """Keep dynamic dispatch through the particles namespace intact."""
    if law is get_coulomb_enhancement_ratio:
        return _unobserved_potential
    if law is get_coulomb_kinetic_limit:
        return _unobserved_kinetic
    if law is get_coulomb_continuum_limit:
        return _unobserved_continuum
    return law
