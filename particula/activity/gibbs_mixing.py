"""Gibbs free energy of mixing for a binary mixture.

Gorkowski, K., Preston, T. C., &#38; Zuend, A. (2019).
Relative-humidity-dependent organic aerosol thermodynamics
Via an efficient reduced-complexity model.
Atmospheric Chemistry and Physics
https://doi.org/10.5194/acp-19-13383-2019
"""

from typing import Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from particula.activity._capture import activity_query, selected
from particula.activity._compat import _deprecated_alias
from particula.activity.bat_blending import get_bat_blending_weights
from particula.activity.bat_coefficients import (
    G19_FIT_HIGH,
    G19_FIT_LOW,
    G19_FIT_MID,
    FitValues,
    get_bat_fit_coefficient,
)
from particula.activity.convert_functional_group import (
    get_bat_hydroxyl_equivalent_descriptors,
)
from particula.util.validate_inputs import validate_inputs


@validate_inputs(
    {
        "molar_mass_ratio": "positive",
        "organic_mole_fraction": "nonnegative",
        "oxygen2carbon": "nonnegative",
        "density": "positive",
    }
)
def get_bat_excess_gibbs_energy_and_derivative(
    molar_mass_ratio: Union[float, NDArray[np.float64]],
    organic_mole_fraction: Union[float, NDArray[np.float64]],
    oxygen2carbon: Union[float, NDArray[np.float64]],
    density: Union[float, NDArray[np.float64]],
    fit_dict: FitValues,
) -> Tuple[
    Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]
]:
    """Compute the Gibbs free energy of mixing for a single fit region.

    This helper evaluates the Gibbs energy and its derivative for the low,
    mid, or high O:C fit indicated by ``fit_dict``. The calculation follows
    Gorkowski et al. (2019) with AIOMFAC-derived coefficients and normalizes
    by :math:`RT` to remain dimensionless.

    Args:
        molar_mass_ratio: Ratio of water to organic molar mass
            (:math:`MW_{water} / MW_{organic}`). Dimensionless.
        organic_mole_fraction: Mole fraction of the organic component.
            Range: [0, 1].
        oxygen2carbon: Oxygen-to-carbon ratio for the organic compound.
        density: Mixture density in kg/m^3 assuming water is the other phase.
        fit_dict: Fit constants defining the selected O:C region (low, mid,
            or high) from the BAT parameterization.

    Returns:
        Tuple containing the Gibbs mixing energy and its derivative with
        respect to the organic mole fraction. Both values are normalized by
        :math:`RT` and share the shape of ``organic_mole_fraction``.

    Examples:
        >>> from particula import activity
        >>> g_mix, dg_dx = activity.get_bat_excess_gibbs_energy_and_derivative(
        ...     molar_mass_ratio=0.09,
        ...     organic_mole_fraction=0.3,
        ...     oxygen2carbon=0.4,
        ...     density=1400.0,
        ...     fit_dict=G19_FIT_LOW,
        ... )

    References:
        Gorkowski, K., Preston, T. C., & Zuend, A. (2019), Equations 1-6 and
        Supplementary Information S1-S2. https://doi.org/10.5194/acp-19-13383-2019
    """
    molar_mass_ratio = np.asarray(molar_mass_ratio, dtype=np.float64)
    organic_mole_fraction = np.asarray(organic_mole_fraction, dtype=np.float64)
    oxygen2carbon = np.asarray(oxygen2carbon, dtype=np.float64)
    density = np.asarray(density, dtype=np.float64)

    c1 = get_bat_fit_coefficient(molar_mass_ratio, oxygen2carbon, fit_dict.a1)
    c2 = get_bat_fit_coefficient(molar_mass_ratio, oxygen2carbon, fit_dict.a2)

    rhor = 997.0 / density  # assumes water is the other fluid

    scaled_molar_mass_ratio = (
        molar_mass_ratio
        * fit_dict.s[1]
        * (1.0 + oxygen2carbon) ** fit_dict.s[0]
    )

    phi2 = organic_mole_fraction / (
        organic_mole_fraction
        + (1.0 - organic_mole_fraction) * scaled_molar_mass_ratio / rhor
    )

    sum1 = c1 + c2 * (1 - 2 * phi2)
    gibbs_mix = phi2 * (1.0 - phi2) * sum1

    # phi2 / x tends to rhor / scaled_molar_mass_ratio at pure water.
    # Keep the interior evaluation used to generate resident lookup tables.
    limit = np.broadcast_to(rhor / scaled_molar_mass_ratio, phi2.shape)
    phi_over_x = np.divide(
        phi2,
        organic_mole_fraction,
        out=limit.copy(),
        where=organic_mole_fraction != 0,
    )
    dphi2dx2 = (scaled_molar_mass_ratio / rhor) * phi_over_x**2

    derivative_gibbs_mix = (
        (1.0 - 2.0 * phi2) * sum1 - 2 * c2 * phi2 * (1.0 - phi2)
    ) * dphi2dx2

    return gibbs_mix, derivative_gibbs_mix


# pylint: disable=too-many-locals
@activity_query("activity.bat.excess")
def get_blended_bat_excess_gibbs_energy_and_derivative(
    molar_mass_ratio: Union[float, NDArray[np.float64]],
    organic_mole_fraction: Union[float, NDArray[np.float64]],
    oxygen2carbon: Union[float, NDArray[np.float64]],
    density: Union[float, NDArray[np.float64]],
    functional_group: Optional[str] = None,
) -> Tuple[
    Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]
]:
    """Blend Gibbs mixing energies across O:C regimes for BAT activity.

    The BAT model interpolates between Gorkowski et al. (2019) fits for low,
    mid, and high oxygen-to-carbon ratios. :func:`get_bat_blending_weights`
    gives smooth transitions so downstream activity coefficient
    calculations remain continuous regardless of single-compound inputs or
    vectorized batches.

    Args:
        molar_mass_ratio: Ratio of water to organic molar mass
            (:math:`MW_{water} / MW_{organic}`). Dimensionless.
        organic_mole_fraction: Mole fraction of the organic component.
            Range: [0, 1].
        oxygen2carbon: Oxygen-to-carbon atomic ratio of the organic compound.
        density: Density of the organic compound in kg/m^3.
        functional_group: Optional functional group for OH-equivalent
            conversion (e.g., "alcohol", "carboxylic_acid", "ether").

    Returns:
        Tuple containing:
            gibbs_mix: Gibbs energy of mixing normalized by :math:`RT`
                (dimensionless).
            derivative_gibbs: Derivative of Gibbs energy with respect to the
                organic mole fraction, normalized by :math:`RT`.

    Examples:
        >>> from particula import activity
        >>> evaluate = (
        ...     activity.get_blended_bat_excess_gibbs_energy_and_derivative
        ... )
        >>> result = evaluate(
        ...     molar_mass_ratio=0.09,
        ...     organic_mole_fraction=0.3,
        ...     oxygen2carbon=0.4,
        ...     density=1400.0,
        ... )

    References:
        Gorkowski et al. (2019), Section 2.2 and SI S2.
        https://doi.org/10.5194/acp-19-13383-2019
    """
    density = np.asarray(density, dtype=np.float64)

    oxygen2carbon, molar_mass_ratio = get_bat_hydroxyl_equivalent_descriptors(
        oxygen2carbon=oxygen2carbon,
        molar_mass_ratio=molar_mass_ratio,
        functional_group=functional_group,
    )

    if all(np.size(v) == 1 for v in (oxygen2carbon, molar_mass_ratio, density)):
        weights = get_bat_blending_weights(molar_mass_ratio, oxygen2carbon)
        return _calculate_gibbs_mix_single(
            float(np.asarray(molar_mass_ratio).item()),
            organic_mole_fraction,
            float(np.asarray(oxygen2carbon).item()),
            float(density.item()),
            weights,
        )

    ratios, fractions, oxygen, densities = np.broadcast_arrays(
        molar_mass_ratio, organic_mole_fraction, oxygen2carbon, density
    )
    weights = get_bat_blending_weights(ratios.ravel(), oxygen.ravel())
    gibbs_mix = np.empty(oxygen.shape, dtype=np.float64)
    derivative = np.empty_like(gibbs_mix)
    for i in range(oxygen.size):
        gibbs_mix.flat[i], derivative.flat[i] = _calculate_gibbs_mix_single(
            ratios.flat[i],
            fractions.flat[i],
            oxygen.flat[i],
            densities.flat[i],
            weights[i],
        )
    return gibbs_mix, derivative


def _calculate_gibbs_mix_single(
    molar_mass_ratio: float,
    organic_mole_fraction: Union[float, NDArray[np.float64]],
    oxygen2carbon: float,
    density: float,
    weights: NDArray[np.float64],
) -> Tuple[
    Union[float, NDArray[np.float64]], Union[float, NDArray[np.float64]]
]:
    """Compute Gibbs free energy for one compound using blended weights.

    Uses the precomputed blending weights to select the appropriate fit
    combinations (low/mid or mid/high O:C) from Gorkowski et al. (2019).

    Args:
        molar_mass_ratio: Ratio of water to organic molar mass.
        organic_mole_fraction: Mole fraction of the organic component.
        oxygen2carbon: Oxygen-to-carbon atomic ratio.
        density: Density of the organic compound in kg/m^3.
        weights: Three-element array of blending weights for low, mid, high
            O:C regions.

    Returns:
        gibbs_mix: Gibbs energy of mixing normalized by :math:`RT`.
        derivative_gibbs: Derivative of Gibbs energy with respect to the
            organic mole fraction, normalized by :math:`RT`.
    """
    if weights[1] > 0:  # if mid region is used
        gibbs_mix_mid, derivative_gibbs_mid = (
            get_bat_excess_gibbs_energy_and_derivative(
                molar_mass_ratio=molar_mass_ratio,
                organic_mole_fraction=organic_mole_fraction,
                oxygen2carbon=oxygen2carbon,
                density=density,
                fit_dict=G19_FIT_MID,
            )
        )

        selected("activity.bat.fit.mid")
        if weights[0] > 0:  # if paired with low oxygen2carbon region
            gibbs_mix_low, derivative_gibbs_low = (
                get_bat_excess_gibbs_energy_and_derivative(
                    molar_mass_ratio=molar_mass_ratio,
                    organic_mole_fraction=organic_mole_fraction,
                    oxygen2carbon=oxygen2carbon,
                    density=density,
                    fit_dict=G19_FIT_LOW,
                )
            )
            selected("activity.bat.fit.low")
            gibbs_mix = weights[0] * gibbs_mix_low + weights[1] * gibbs_mix_mid
            derivative_gibbs = (
                weights[0] * derivative_gibbs_low
                + weights[1] * derivative_gibbs_mid
            )
        else:  # else paired with high oxygen2carbon region
            gibbs_mix_high, derivative_gibbs_high = (
                get_bat_excess_gibbs_energy_and_derivative(
                    molar_mass_ratio=molar_mass_ratio,
                    organic_mole_fraction=organic_mole_fraction,
                    oxygen2carbon=oxygen2carbon,
                    density=density,
                    fit_dict=G19_FIT_HIGH,
                )
            )
            if weights[2] > 0:
                selected("activity.bat.fit.high")
            gibbs_mix = weights[2] * gibbs_mix_high + weights[1] * gibbs_mix_mid
            derivative_gibbs = (
                weights[2] * derivative_gibbs_high
                + weights[1] * derivative_gibbs_mid
            )
    else:  # when only high 2OC region is used
        gibbs_mix, derivative_gibbs = (
            get_bat_excess_gibbs_energy_and_derivative(
                molar_mass_ratio=molar_mass_ratio,
                organic_mole_fraction=organic_mole_fraction,
                oxygen2carbon=oxygen2carbon,
                density=density,
                fit_dict=G19_FIT_HIGH,
            )
        )
        selected("activity.bat.fit.high")
    return gibbs_mix, derivative_gibbs


# Deprecated compatibility aliases
gibbs_of_mixing = _deprecated_alias(
    "gibbs_of_mixing", get_bat_excess_gibbs_energy_and_derivative
)
gibbs_mix_weight = _deprecated_alias(
    "gibbs_mix_weight", get_blended_bat_excess_gibbs_energy_and_derivative
)
