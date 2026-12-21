"""Dimensionless coagulation for the transition regime."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import (
    current_witness,
    seen_marks,
    transport_witness,
)
from particula.particles.properties import coulomb_enhancement
from particula.util.machine_limit import get_safe_exp


@coulomb_enhancement._isolate_callbacks
def get_dimensional_kernel(
    dimensionless_kernel: NDArray[np.float64],
    coulomb_potential_ratio: NDArray[np.float64],
    sum_of_radii: NDArray[np.float64],
    reduced_mass: NDArray[np.float64],
    reduced_friction_factor: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate the dimensioned coagulation kernel for each particle pair.

    This function computes the dimensioned coagulation kernel from the
    dimensionless coagulation kernel and the reduced quantities. All inputs
    are square matrices, representing all particle-particle interactions.

    Args:
        dimensionless_kernel: The dimensionless coagulation kernel (H)
            [dimensionless].
        coulomb_potential_ratio: The Coulomb potential ratio [dimensionless].
        sum_of_radii: The sum of the radii of the particles [m].
        reduced_mass: The reduced mass of the particles [kg].
        reduced_friction_factor: The reduced friction factor of the
            particles [kg/s].

    Returns:
        The dimensioned coagulation kernel, as a square matrix, of all
            particle-particle interactions [m³/s].

    References:
        - Gopalakrishnan and Hogan (2012), Coulomb-influenced collisions in
          aerosols and dusty plasmas, Eq. (8a) solved for the pair rate.
          https://doi.org/10.1103/PhysRevE.85.026410
    """
    # The callback boundary covers both factors and the final arithmetic.
    coulomb_kinetic_limit = coulomb_enhancement._kinetic(
        coulomb_potential_ratio
    )
    coulomb_continuum_limit = coulomb_enhancement._continuum(
        coulomb_potential_ratio
    )
    return (
        dimensionless_kernel
        * reduced_friction_factor
        * sum_of_radii**3
        * coulomb_kinetic_limit**2
        / (reduced_mass * coulomb_continuum_limit)
    )


def get_hard_sphere_kernel(
    diffusive_knudsen: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Hard sphere approximation for the dimensionless coagulation kernel.

    This function provides a hard sphere approximation for the dimensionless
    coagulation kernel based on the diffusive Knudsen number.

    Args:
        diffusive_knudsen: The diffusive Knudsen number (K_nD)
            [dimensionless].

    Returns:
        The dimensionless coagulation kernel (H) [dimensionless].

    Raises:
        ValueError: If diffusive_knudsen contains negative values, NaN, or
            infinity.

    References:
    - Gopalakrishnan and Hogan (2011), Determination of the Transition
      Regime Collision Kernel from Mean First Passage Times, Eq. (14).
      https://doi.org/10.1080/02786826.2011.601775
    - Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced
      collisions in aerosols and dusty plasmas. Physical Review E, 85, 026410,
      equation (5) for the hard-sphere fit and its four coefficients.
      https://doi.org/10.1103/PhysRevE.85.026410
    """
    negative = (
        diffusive_knudsen < 0
        if type(diffusive_knudsen) is float
        else np.any(diffusive_knudsen < 0)
    )
    if negative:
        raise ValueError("Particle sizes must be non-negative")
    if np.any(np.isnan(diffusive_knudsen)):
        raise ValueError("Invalid particle sizes")
    if np.any(np.isinf(diffusive_knudsen)):
        raise ValueError("Invalid particle sizes")

    continuum_limit = 4 * np.pi * diffusive_knudsen**2

    fit_constants = [25.836, 11.211, 3.502, 7.211]

    numerator = (
        continuum_limit
        + (fit_constants[0] * diffusive_knudsen**3)
        + ((8 * np.pi) ** (1 / 2) * fit_constants[1] * diffusive_knudsen**4)
    )
    denominator = (
        1
        + (fit_constants[2] * diffusive_knudsen)
        + (fit_constants[3] * diffusive_knudsen**2)
        + (fit_constants[1] * diffusive_knudsen**3)
    )
    return numerator / denominator


@coulomb_enhancement._isolate_callbacks
def get_coulomb_kernel_dyachkov2007(
    diffusive_knudsen: Union[float, NDArray[np.float64]],
    coulomb_potential_ratio: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Dyachkov et al. (2007) approximation for the dimensionless kernel.

    This function accounts for the Coulomb potential between particles using
    the Dyachkov et al. (2007) approximation.

    Args:
        diffusive_knudsen: The diffusive Knudsen number (K_nD)
            [dimensionless].
        coulomb_potential_ratio: The Coulomb potential ratio (phi_E)
            [dimensionless].

    Returns:
        The dimensionless coagulation kernel (H) [dimensionless].

    References:
    - D'yachkov, L. G., Khrapak, A. G., Khrapak, S. A., & Morfill, G. E.
      (2007). Model of grain charging in collisional plasmas accounting for
      collisionless layer. Physics of Plasmas, 14, 042102.
      https://doi.org/10.1063/1.2713719
    """
    coulomb_potential_ratio = np.maximum(
        coulomb_potential_ratio, 1e-16
    )  # Avoid division by zero

    continuum_limit = 4 * np.pi * diffusive_knudsen**2
    kinetic = coulomb_enhancement._kinetic(coulomb_potential_ratio)
    continuum = coulomb_potential_ratio / -np.expm1(-coulomb_potential_ratio)

    ratio_k_c = kinetic / continuum
    adjustment_factor = 1 + diffusive_knudsen * ratio_k_c

    # collected terms
    exponential_decay = np.exp(-coulomb_potential_ratio / adjustment_factor)
    term1 = np.sqrt(2 * np.pi) * diffusive_knudsen * kinetic * exponential_decay

    # Algebraically equivalent differences avoid cancellation near neutrality
    # and when the diffusive Knudsen number is large.
    term2 = 1 + (
        2 + diffusive_knudsen * ratio_k_c
    ) * diffusive_knudsen * ratio_k_c * -np.expm1(
        -coulomb_potential_ratio
        / (adjustment_factor * (2 + diffusive_knudsen * ratio_k_c))
    )
    term3 = -np.expm1(-coulomb_potential_ratio / adjustment_factor)
    term4 = -np.expm1(-coulomb_potential_ratio)

    # Using vectorized operations to combine terms
    return continuum_limit / (term1 / term2 + term3 / term4)


@coulomb_enhancement._isolate_callbacks
def get_coulomb_kernel_gatti2008(
    diffusive_knudsen: Union[float, NDArray[np.float64]],
    coulomb_potential_ratio: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Gatti et al. (2008) approximation for the dimensionless kernel.

    This function accounts for the Coulomb potential between particles using
    the Gatti et al. (2008) approximation.

    Args:
        diffusive_knudsen: The diffusive Knudsen number (K_nD)
            [dimensionless].
        coulomb_potential_ratio: The Coulomb potential ratio (phi_E)
            [dimensionless].

    Returns:
        The dimensionless coagulation kernel (H) [dimensionless].

    References:
    - Gatti, M., & Kortshagen, U. (2008). Analytical model of particle
      charging in plasmas over a wide range of collisionality. Physical Review
      E - Statistical, Nonlinear, and Soft Matter Physics, 78(4).
      https://doi.org/10.1103/PhysRevE.78.046402
    """
    bool_mask = coulomb_potential_ratio >= 0
    # Ensure no division by zero
    coulomb_potential_ratio = np.maximum(coulomb_potential_ratio, 1e-16)

    kinetic = coulomb_enhancement._kinetic(coulomb_potential_ratio)
    continuum = coulomb_enhancement._continuum(coulomb_potential_ratio)

    continuum_limit = 4 * np.pi * diffusive_knudsen**2
    pi_sqrt = np.sqrt(np.pi)

    factored_term = (pi_sqrt * continuum * coulomb_potential_ratio * 1.22) / (
        2 * kinetic * diffusive_knudsen
    )
    exponential_decay = get_safe_exp(-factored_term)

    term1 = continuum_limit * (1 - (1 + factored_term) * exponential_decay)
    term2 = (
        np.sqrt(8 * np.pi)
        * diffusive_knudsen
        * (
            1
            + (
                2
                * pi_sqrt
                * (1.22**3)
                * continuum
                * (coulomb_potential_ratio**3)
            )
            / (9 * (kinetic**2) * diffusive_knudsen)
        )
        * exponential_decay
    )
    # coulomb_potential_ratio is below 0 returns hard sphere
    return np.where(
        bool_mask,
        term1 + term2,
        get_hard_sphere_kernel(diffusive_knudsen),
    )


def get_coulomb_kernel_gopalakrishnan2012(
    diffusive_knudsen: Union[float, NDArray[np.float64]],
    coulomb_potential_ratio: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Gopalakrishnan and Hogan (2012) dimensionless coagulation kernel.

    This function accounts for the Coulomb potential between particles using
    the Gopalakrishnan and Hogan (2012) approximation. Positive potential
    denotes attraction. Particula uses Eqs. (17)–(18) only for potential
    above 0.5 and minimum Knudsen number below 2.5. Otherwise it uses
    Eq. (5), including at equality and outside the fitted regime.

    Args:
        diffusive_knudsen: The diffusive Knudsen number (K_nD)
            [dimensionless].
        coulomb_potential_ratio: The Coulomb potential ratio (phi_E)
            [dimensionless].

    Returns:
        The dimensionless coagulation kernel (H) [dimensionless].

    References:
    - Gopalakrishnan, R., & Hogan, C. J. (2012). Coulomb-influenced collisions
      in aerosols and dusty plasmas. Physical Review E - Statistical, Nonlinear
      and Soft Matter Physics, 85(2).
      https://doi.org/10.1103/PhysRevE.85.026410
    """
    seen = seen_marks()
    guard = None
    # For ordinary Python floats in this range, even the fourth power
    # and the ratio with the potential floor stay normal in float64.
    if (
        seen is not None
        and not (
            type(diffusive_knudsen) is float
            and type(coulomb_potential_ratio) is float
            and 1e-40 <= diffusive_knudsen <= 1e40
            and -1e40 <= coulomb_potential_ratio <= 1e40
        )
        and np.geterrcall() is not None
    ):
        guard = _mask_diagnostics()
    try:
        # Condition for the transition regime
        bool_mask = coulomb_potential_ratio > 0.5
        # Ensure no division by zero
        safe_potential = np.maximum(coulomb_potential_ratio, 1e-12)

        # Calculate the continuum limit
        continuum_limit = 4 * np.pi * diffusive_knudsen**2
        min_fxn = np.minimum(
            diffusive_knudsen,
            3 * diffusive_knudsen / (2 * safe_potential),
        )
        # Ensure min_fxn does not contain invalid values
        min_fxn = np.maximum(min_fxn, 1e-16)
        # Condition for the transition regime
        selected = (min_fxn < 2.5) & bool_mask
        result = np.where(
            selected,
            continuum_limit / (1 + 1.598 * min_fxn**1.1709),
            get_hard_sphere_kernel(diffusive_knudsen),
        )
    finally:
        if guard is not None:
            guard.close()

    if seen is not None:
        witness = current_witness()
        if witness is not None:
            witness.charged_reference(selected, diffusive_knudsen)
        elif (
            _MODEL in seen
            and type(selected) is np.bool_
            and (_CORRECTION if selected else _FIT) in seen
        ):
            return result
        elif not (_MODEL in seen and _FIT in seen and _CORRECTION in seen):
            _record_selection(
                selected, result, diffusive_knudsen, coulomb_potential_ratio
            )
    return result


def _mask_diagnostics():
    """Hide both the collector and any provisional matrix from callbacks."""
    from contextlib import ExitStack

    from particula.citations._collection import suppress

    guard = ExitStack()
    guard.enter_context(suppress())
    guard.callback(transport_witness.reset, transport_witness.set(None))
    return guard


_MODEL = "coagulation.charged.gopalakrishnan"
_FIT = "coagulation.charged.hard_sphere"
_CORRECTION = "coagulation.charged.attraction"


def _record_selection(selected, result, kn, potential):
    """Credit only selected terms for supplied dimensionless inputs."""
    from particula._citation_guard import native_real
    from particula.citations._collection import _current, mark

    if (
        _current() is None
        or not native_real(kn)
        or not native_real(potential)
        or not result.size
        or not np.isfinite(result.min())
        or not np.isfinite(result.max())
        or not coulomb_enhancement._finite(potential)
    ):
        return
    mark(_MODEL)
    if not np.all(selected):
        mark(_FIT)
    if np.any(selected):
        mark(_CORRECTION)


def get_coulomb_kernel_chahl2019(
    diffusive_knudsen: Union[float, NDArray[np.float64]],
    coulomb_potential_ratio: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Chahl and Gopalakrishnan (2019) dimensionless coagulation kernel.

    This function accounts for the Coulomb potential between particles using
    the Chahl and Gopalakrishnan (2019) approximation.

    Args:
        diffusive_knudsen: The diffusive Knudsen number (K_nD)
            [dimensionless].
        coulomb_potential_ratio: The Coulomb potential ratio (phi_E)
            [dimensionless].

    Returns:
        The dimensionless coagulation kernel (H) [dimensionless].

    References:
        - Chahl, H. S., & Gopalakrishnan, R. (2019). High potential, near free
          molecular regime Coulombic collisions in aerosols and dusty plasmas.
          Aerosol Science and Technology, 53(8), 933-957.
          https://doi.org/10.1080/02786826.2019.1614522
    """
    bool_mask = coulomb_potential_ratio > 0
    # Ensure no division by zero
    coulomb_potential_ratio = np.maximum(coulomb_potential_ratio, 1e-12)

    correction0 = 2.5
    correction1 = 4.528 * np.exp(
        -1.088 * coulomb_potential_ratio
    ) + 0.7091 * np.log(1 + 1.527 * coulomb_potential_ratio)
    correction2 = 11.36 * (coulomb_potential_ratio**0.272) - 10.33
    correction3 = -0.003533 * coulomb_potential_ratio + 0.05971
    diff_knudsen_log = np.log(diffusive_knudsen)

    correction_mu = (correction2 / correction0) * (
        (1 + correction3 * (diff_knudsen_log - correction1) / correction0)
        ** (-1 / correction3 - 1)
        * np.exp(
            -1
            * (1 + correction3 * (diff_knudsen_log - correction1) / correction0)
            ** (-1 / correction3)
        )
    )
    return np.where(
        bool_mask,
        get_safe_exp(correction_mu) * get_hard_sphere_kernel(diffusive_knudsen),
        get_hard_sphere_kernel(diffusive_knudsen),
    )
