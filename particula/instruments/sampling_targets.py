"""Historical size-selective sampling targets for inert particles.

Hinds, Aerosol Technology, 2nd ed. (1999), pp. 246, 250–251 and 254,
Eqs. 11.7, 11.10–11 and 11.15–16, Table 11.5. These nominal ambient
fractions assume wind speeds below 4 m/s. They do not predict personal
deposition or instrument performance or establish regulatory compliance.

All input precisions share the inclusive float64 endpoint 100e-6 m so
promoting a valid float64 diameter to a wider type preserves its validity.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr


def _has_masked_diameter(value: ArrayLike) -> bool:
    """Check masks before NumPy can discard them in a nested sequence."""
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, memoryview)
    ):
        return any(_has_masked_diameter(item) for item in value)
    return np.ma.is_masked(value)


def _sampling_fraction(
    aerodynamic_diameter: ArrayLike, *, offset: float | None = None
) -> float | NDArray[np.float64]:
    """Apply inhalability once, with an optional conditional normal tail."""
    if _has_masked_diameter(aerodynamic_diameter):
        raise ValueError("aerodynamic_diameter must not contain masked values")
    diameter = np.asarray(aerodynamic_diameter)
    if diameter.dtype.kind not in "iuf":
        raise ValueError("aerodynamic_diameter must contain real numbers")
    if not np.all((diameter > 0) & (diameter <= np.float64(100e-6))):
        raise ValueError("aerodynamic_diameter must be in (0, 100e-6] m")

    # Keep wider inputs through the logarithm so tiny diameters stay positive.
    diameter_um = diameter * np.float64(1e6)
    fraction = 0.5 * (1 + np.exp(-0.06 * diameter_um))
    if offset is not None:
        # Phi(-x) avoids cancellation in 1 - Phi(x) for large diameters.
        argument = offset - 2.466 * np.log(diameter_um)
        fraction *= ndtr(np.asarray(argument, dtype=np.float64))
    return (
        float(fraction)
        if fraction.ndim == 0
        else np.asarray(fraction, dtype=np.float64)
    )


def get_inhalable_fraction(
    aerodynamic_diameter: ArrayLike,
) -> float | NDArray[np.float64]:
    """Return the nominal ambient fraction entering the nose or mouth.

    Hinds (1999), Eq. 11.7, for inert particles in winds below 4 m/s.

    Args:
        aerodynamic_diameter: Positive finite aerodynamic diameter in metres
            through 100 µm, scalar or array of any shape.

    Returns:
        Dimensionless inhalable target as a float or same-shape array.

    Raises:
        ValueError: A diameter is masked, nonreal or outside the stated range.
    """
    return _sampling_fraction(aerodynamic_diameter)


def get_thoracic_fraction(
    aerodynamic_diameter: ArrayLike,
) -> float | NDArray[np.float64]:
    """Return the nominal ambient fraction passing beyond the larynx.

    Hinds (1999), Eqs. 11.15–16, for inert particles in winds below 4 m/s.
    This target already includes inhalability.

    Args:
        aerodynamic_diameter: Positive finite aerodynamic diameter in metres
            through 100 µm, scalar or array of any shape.

    Returns:
        Dimensionless thoracic target as a float or same-shape array.

    Raises:
        ValueError: A diameter is masked, nonreal or outside the stated range.
    """
    return _sampling_fraction(aerodynamic_diameter, offset=6.053)


def get_respirable_fraction(
    aerodynamic_diameter: ArrayLike,
) -> float | NDArray[np.float64]:
    """Return the nominal ambient fraction reaching the alveolar region.

    Hinds (1999), Eqs. 11.10–11, for inert particles in winds below 4 m/s.
    This target already includes inhalability.

    Args:
        aerodynamic_diameter: Positive finite aerodynamic diameter in metres
            through 100 µm, scalar or array of any shape.

    Returns:
        Dimensionless respirable target as a float or same-shape array.

    Raises:
        ValueError: A diameter is masked, nonreal or outside the stated range.
    """
    return _sampling_fraction(aerodynamic_diameter, offset=3.568)
