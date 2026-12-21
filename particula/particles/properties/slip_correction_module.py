"""Cunningham slip correction for a spherical particle in a gas."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import seen_marks
from particula.util.validate_inputs import validate_inputs

_SCOPE = "particle.transport.slip.numpy"


@validate_inputs({"knudsen_number": "nonnegative"})
def get_cunningham_slip_correction(
    knudsen_number: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the Cunningham slip correction factor for small particles in a
    fluid.

    The slip correction factor (C_c) accounts for non-continuum effects on
    small particles, correcting for the no-slip assumption used in Stokes'
    law. It is calculated using:

    - C_c = 1 + Kn × (1.257 + 0.4 × exp(-1.1 / Kn))
        - Kn is the molecular mean free path divided by sphere radius
          (twice the mean free path divided by diameter). At zero, C_c = 1.

    Args:
        knudsen_number: Knudsen number (dimensionless).

    Returns:
        Slip correction factor (dimensionless).

    Examples:
        ``` py title="Example"
        import particula as par
        par.particles.get_cunningham_slip_correction(0.1)
        # Output: 1.1257006680680317
        ```

    References:
        - C. N. Davies (1945), Definitive equations for the fluid resistance
          of spheres, abstract, slip correction in gases.
          https://doi.org/10.1088/0959-5309/57/4/301
        - Mailler et al. (2023), AerSett v1.0, Section 5, Eqs. (19), (22).
          https://doi.org/10.5194/gmd-16-1119-2023
    """
    # At Kn = 0 the exponent tends to negative infinity and Cc tends to one.
    exponent = np.divide(
        -1.1,
        knudsen_number,
        out=np.full_like(knudsen_number, -np.inf, dtype=np.float64),
        where=knudsen_number != 0,
    )
    result = 1 + knudsen_number * (1.257 + 0.4 * np.exp(exponent))
    seen = seen_marks()
    if seen is not None and _SCOPE not in seen:
        _record_slip(knudsen_number, result)
    return result


def _record_slip(knudsen_number, result):
    """Record only a nonempty, finite result of native arithmetic."""
    from particula.citations._collection import _current, mark
    from particula.citations._numeric import native_real

    if _current() is None or not native_real(knudsen_number):
        return
    # The fit is >= 1 for nonnegative inputs. Only its upper end can overflow.
    if native_real(result) and np.size(result) and np.isfinite(np.max(result)):
        mark(_SCOPE)
