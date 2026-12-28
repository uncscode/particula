"""Organic density estimation utilities.

Provides helper functions that implement the Girolami (1994) “back-of-the-
envelope” method for estimating the density of organic compounds from their
elemental composition.
"""

from typing import Optional, Union

import numpy as np
from numpy.typing import NDArray

from particula.activity.ratio import get_molar_mass_from_ratio

# molar masses in g/mol
MASS_C = 12.01
MASS_O = 16.0
MASS_H = 1.008
MASS_N = 14.0067


def get_organic_density_estimate(
    molar_mass: float,
    oxygen2carbon: float,
    hydrogen2carbon: Optional[float] = None,
    nitrogen2carbon: Optional[float] = None,
    mass_ratio_convert: bool = False,
) -> float:
    """Estimate the density of an organic molecule via the Girolami method.

    The original paper proposes an empirical two-step approach:

    1.  Base density (ρ₀) is obtained from
        ρ₀ = M / (5 · n_C · (2 + H:C + 2 · O:C + 2 · N:C)) #[g cm⁻³]

    2.  A polar-functional correction is applied:
        ρ = ρ₀ × [1 + min(0.1 · n_C · (O:C + N:C), 0.3)]

        -  M is the molar mass [g mol⁻¹]
        -  n_C is the number of carbon atoms in the molecule
        -  H:C, O:C, N:C are atomic ratios.

    Args:
        molar_mass: Molar mass of the compound in g mol⁻¹. If
            ``mass_ratio_convert`` is ``True`` this is interpreted as a mass
            ratio and is internally converted to molar mass.
        oxygen2carbon: Atomic O:C ratio.
        hydrogen2carbon: Atomic H:C ratio. If omitted, ``None``, or below
            0.1, the estimate assumes H:C = 2 − O:C.
        nitrogen2carbon: Atomic N:C ratio.  ``None`` defaults to 0.
        mass_ratio_convert: If ``True`` convert ``molar_mass`` from a mass
            ratio to molar mass using
            ``particula.activity.ratio.get_molar_mass_from_ratio``.

    Returns:
        Estimated density of the compound in kg m⁻³.

    Examples:
        ```py title="Single compound"
        from particula.particles import (
            get_organic_density_estimate,
        )

        # Succinic acid (C4H6O4)
        rho = get_organic_density_estimate(
            118.09, oxygen2carbon=1.0, hydrogen2carbon=1.5
        )
        print(round(rho))  # 1396
        ```

    References:
    - G. S. Girolami, “A Simple ‘Back of the Envelope’ Method for Estimating
        the Densities and Molecular Volumes of Liquids and Solids,” *J. Chem.
        Educ.*, 71 (11), 962 (1994).  DOI:10.1021/ed071p962
    """
    if nitrogen2carbon is None:
        nitrogen2carbon = 0
    if hydrogen2carbon is None or hydrogen2carbon < 0.1:
        hydrogen2carbon = 2.0 - oxygen2carbon
    if mass_ratio_convert:
        molar_mass = get_molar_mass_from_ratio(molar_mass)

    number_carbons = molar_mass / (
        MASS_C
        + hydrogen2carbon * MASS_H
        + oxygen2carbon * MASS_O
        + nitrogen2carbon * MASS_N
    )
    rho1 = molar_mass / (
        5.0
        * number_carbons
        * (2.0 + hydrogen2carbon + oxygen2carbon * 2.0 + nitrogen2carbon * 2.0)
    )
    density_g_per_cm3 = rho1 * (
        1.0
        + min(
            number_carbons * oxygen2carbon * 0.1
            + number_carbons * nitrogen2carbon * 0.1,
            0.3,
        )
    )
    return density_g_per_cm3 * 1_000.0  # kg m⁻³


def get_organic_density_array(
    molar_mass: Union[list[float], NDArray[np.float64]],
    oxygen2carbon: Union[list[float], NDArray[np.float64]],
    hydrogen2carbon: Optional[Union[list[float], NDArray[np.float64]]] = None,
    nitrogen2carbon: Optional[Union[list[float], NDArray[np.float64]]] = None,
    mass_ratio_convert: bool = False,
) -> NDArray[np.float64]:
    """Vectorised wrapper around ``get_organic_density_estimate``.

    Applies the Girolami density estimate element-wise to one-dimensional NumPy
    arrays or lists of molecular properties.

    Args:
        molar_mass: Molar masses in g mol⁻¹ or dimensionless water-to-organic
            molar mass ratios if ``mass_ratio_convert`` is ``True``.
        oxygen2carbon: Sequence of atomic O:C ratios.
        hydrogen2carbon: Atomic H:C ratios. If omitted or ``None``, each
            compound uses H:C = 2 − O:C. Individual ratios below 0.1 also
            use this estimate.
        nitrogen2carbon: Sequence of atomic N:C ratios (optional).
        mass_ratio_convert: Propagate conversion flag to the scalar helper.

    Returns:
        NumPy array of estimated densities in kg m⁻³ having the same shape as
            the input arrays.

    Examples:
        ```py title="Batch calculation"
        import numpy as np
        from particula.particles import (
            get_organic_density_array,
        )

        mm = np.array([118.09, 200.0])
        oc = np.array([1.0, 0.5])
        hc = np.array([1.5, -1.0])  # Estimate H:C for the second compound.

        rho = get_organic_density_array(mm, oc, hc)
        print(np.round(rho, 0))  # [1396. 1243.]
        ```

    References:
    - G. S. Girolami, “A Simple ‘Back of the Envelope’ Method for Estimating
        the Densities and Molecular Volumes of Liquids and Solids,” *J. Chem.
        Educ.*, 71 (11), 962 (1994).  DOI:10.1021/ed071p962
    """
    mm = np.asarray(molar_mass, dtype=float)
    oc = np.asarray(oxygen2carbon, dtype=float)
    hc = (
        None
        if hydrogen2carbon is None
        else np.asarray(hydrogen2carbon, dtype=float)
    )
    nc = (
        None
        if nitrogen2carbon is None
        else np.asarray(nitrogen2carbon, dtype=float)
    )
    density = np.empty(mm.shape, dtype=float)
    for i, molar in enumerate(mm):
        hc_run = None if hc is None else hc[i]
        nc_run = None if nc is None else nc[i]
        density[i] = get_organic_density_estimate(
            molar_mass=molar,
            oxygen2carbon=oc[i],
            hydrogen2carbon=hc_run,
            nitrogen2carbon=nc_run,
            mass_ratio_convert=mass_ratio_convert,
        )
    return density
