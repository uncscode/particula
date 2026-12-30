"""Convert between volumes using κ-Köhler relation.

These functions compute water activity and kappa parameter influence on
volume partitioning between solute and water.

References:
    - Petters, M. D. & Kreidenweis, S. M. (2007). A single parameter
      representation of hygroscopic growth and cloud condensation nucleus
      activity. Atmospheric Chemistry and Physics, 7, 1961–1971.
      Equation (2) relates water activity to κ and the dry and water volumes.
      Equation (4) gives their sum as the total volume.
      https://doi.org/10.5194/acp-7-1961-2007
"""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.particles._property_citations import (
    observing,
    property_query,
    require_native,
    select,
)

_ACTIVITY_CAP = 1 - 1e-16


def _growth_uses(volume, activity, kappa, *, floor=False):
    """Credit only represented interior values and flag boundary handling."""
    if observing():
        v, a, k = np.broadcast_arrays(volume, activity, kappa)
        require_native(np.all((v >= 0) & (a >= 0) & (a <= 1) & (k >= 0)))
        interior = (a > 1e-16) & (a < 1)
        if floor:
            interior &= k >= 1e-16
        else:
            interior &= a <= _ACTIVITY_CAP
        if np.any(interior):
            select("particle.activation.volumes")
        if not np.all(interior):
            select("particle.activation.volume_limits")


@property_query()
def get_solute_volume_from_kappa(
    volume_total: Union[float, np.ndarray],
    kappa: Union[float, np.ndarray],
    water_activity: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Calculate the solute volume from the total solution volume using κ-Köhler
    theory.

    The relation for κ-Köhler can be written as:
    - V_solute = V_total × F
      where F depends on kappa and water activity (aw), ensuring that
      for aw → 0, V_solute → V_total.

    Args:
        volume_total: Volume of the total solution in m³.
        kappa: Dimensionless hygroscopicity.
        water_activity: Dimensionless water activity in [0, 1].

    Returns:
        Solute volume in m³ on the broadcast shape of the inputs.

    Examples:
        ``` py  title="Example Usage"
        import particula as par
        v_sol = par.particles.get_solute_volume_from_kappa(1e-18, 0.8, 0.9)
        print(f"{v_sol:.4e} m³")
        # Output: 1.2195e-19 m³
        ```

    References:
        - Petters, M. D. & Kreidenweis, S. M. (2007). "A single parameter
          representation of hygroscopic growth and cloud condensation nucleus
          activity." Atmos. Chem. Phys.
    """
    _growth_uses(volume_total, water_activity, kappa, floor=True)
    kappa = np.maximum(kappa, 1e-16)
    dry = np.asarray(water_activity) <= 1e-16
    # Use a finite interior value for dry entries before selecting the limit.
    activity = np.where(dry, 0.5, water_activity)
    solute_fraction = (activity - 1) / (activity * (1 - kappa - 1 / activity))
    return volume_total * np.where(dry, 1.0, solute_fraction)


@property_query()
def get_water_volume_from_kappa(
    volume_solute: Union[float, NDArray[np.float64]],
    kappa: Union[float, NDArray[np.float64]],
    water_activity: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the water volume from the solute volume, κ parameter, and water
    activity.

    This uses κ-Köhler-type relations where:
    - V_water = V_solute × ( κ / (1/aw - 1) ), ensuring that for aw → 0,
      V_water → 0.

    Args:
        volume_solute: Volume of solute in m³.
        kappa: Dimensionless hygroscopicity.
        water_activity: Dimensionless water activity in [0, 1]. Values at
            unity are capped just below unity before computing water volume.

    Returns:
        Water volume in m³ on the broadcast shape of the inputs.

    Examples:
        ``` py title="Example Usage"
        import particula as par
        v_water = par.particles.get_water_volume_from_kappa(1e-19, 0.5, 0.95)
        print(f"{v_water:.4e} m³")
        # Output: 9.5000e-19 m³
        ```

    References:
        - Petters, M. D. & Kreidenweis, S. M. (2007). "A single parameter
          representation of hygroscopic growth and cloud condensation nucleus
          activity." Atmos. Chem. Phys.
    """
    _growth_uses(volume_solute, water_activity, kappa)
    activity = np.minimum(water_activity, _ACTIVITY_CAP)
    dry = activity <= 1e-16
    safe_activity = np.where(dry, 0.5, activity)
    water_volume = volume_solute * kappa / (1 / safe_activity - 1)
    return np.where(dry, 0.0, water_volume)[()]


@property_query()
def get_kappa_from_volumes(
    volume_solute: Union[float, np.ndarray],
    volume_water: Union[float, np.ndarray],
    water_activity: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Compute the κ parameter from known volumes of solute and water, given
    water activity.

    Rearranging κ-Köhler-based relationships, we have:
    - κ = ( (1/aw) - 1 ) × (V_water / V_solute).

    Args:
        volume_solute: Solute volume (float or NDArray).
        volume_water: Water volume (float or NDArray).
        water_activity: Water activity (float or NDArray, 0 < aw ≤ 1).

    Returns:
        The kappa parameter (float or NDArray).

    Examples:
        ``` py title="Estimate κ from solute and water volumes"
        import particula as par
        kappa_val = par.particles.get_kappa_from_volumes(1e-19, 4e-19, 0.95)
        print(f"{kappa_val:.5f}")
        # Output: 0.21053
        ```

    References:
        - Petters, M. D. & Kreidenweis, S. M. (2007). "A single parameter
          representation of hygroscopic growth and cloud condensation nucleus
          activity." Atmos. Chem. Phys.
    """
    if observing():
        dry, water, activity = np.broadcast_arrays(
            volume_solute, volume_water, water_activity
        )
        require_native(
            np.all((dry > 0) & (water >= 0) & (activity > 0) & (activity <= 1))
        )
        capped = (activity == 1) | (activity > _ACTIVITY_CAP)
        if np.any(~capped):
            select("particle.activation.volumes")
        if np.any(capped):
            select("particle.activation.volume_limits")
    # Avoid division by zero
    water_activity = np.where(
        water_activity > _ACTIVITY_CAP, _ACTIVITY_CAP, water_activity
    )

    return (1 / water_activity - 1) * volume_water / volume_solute


def get_water_volume_in_mixture(
    volume_solute_dry: Union[float, np.ndarray],
    volume_fraction_water: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Calculate water volume in mixture from specified water fraction.

    The relationship is:

    - V_water = (φ_water × V_solute_dry) / (1 - φ_water)
        - φ_water is the water volume fraction.

    Args:
        volume_solute_dry: Volume of the solute (float), excluding water.
        volume_fraction_water: Fraction of water volume in the total mixture
            (float, 0 ≤ φ_water < 1).

    Returns:
        The water volume (float), in the same units as volume_solute_dry.

    Examples:
        ``` py title="Example Usage"
        import particula as par
        v_water = par.particles.get_water_volume_in_mixture(100.0, 0.8)
        print(f"{v_water:.1f}")
        # Output: 400.0
        ```

    References:
        - "Volume Fractions in Mixture Calculations," Standard Chemistry Texts.
    """
    return (
        volume_fraction_water * volume_solute_dry / (1 - volume_fraction_water)
    )
