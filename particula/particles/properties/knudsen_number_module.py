"""Module for calculating Knudsen number."""

import logging
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import seen_marks
from particula.util.validate_inputs import validate_inputs

logger = logging.getLogger("particula")
_SCOPE = "particle.transport.knudsen.numpy"


@validate_inputs(
    {
        "mean_free_path": "nonnegative",
        "particle_radius": "nonnegative",
    }
)
def get_knudsen_number(
    mean_free_path: Union[float, NDArray[np.float64]],
    particle_radius: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate Knudsen number (Kn) from mean free path and radius.

    The Knudsen number (Kn) indicates whether a flow is in the continuum
    regime or the free molecular regime. It is computed by:

    - Kn = λ / r = 2λ / D, with particle diameter D = 2r
        - Kn is the Knudsen number (dimensionless),
        - λ is the mean free path in meters (m),
        - r is the particle radius in meters (m).

    Args:
        mean_free_path: Mean free path of the gas molecules in meters (m).
        particle_radius: Radius of the particle in meters (m).

    Returns:
        The Knudsen number, which is the ratio of the mean free path to the
            particle radius.

    Examples:
        ``` py title="Example Usage"
        import particula as par
        par.particles.get_knudsen_number(6.5e-8, 1.0e-7)
        # Output: 0.65
        ```

    References:
        - Mailler et al. (2023), AerSett v1.0, Section 5, Eq. (19).
          https://doi.org/10.5194/gmd-16-1119-2023
    """
    if isinstance(mean_free_path, float) and isinstance(
        particle_radius, (float, np.ndarray)
    ):
        result = mean_free_path / particle_radius
    elif isinstance(mean_free_path, np.ndarray) and isinstance(
        particle_radius, np.ndarray
    ):
        if (
            mean_free_path.size == particle_radius.size
            or mean_free_path.size == 1
            or particle_radius.size == 1
        ):
            result = mean_free_path / particle_radius
        else:
            # Rows index radii, columns index gas mean free paths.
            radii = particle_radius[:, np.newaxis]
            result = mean_free_path[np.newaxis, :] / radii
    else:
        if isinstance(mean_free_path, np.ndarray) and isinstance(
            particle_radius, float
        ):
            message = (
                "The input arrays must have the same size"
                " or one of them must have size 1"
            )
            logger.error(message)
            raise ValueError(message)
        message = "The input must be a float or a numpy array"
        logger.error(message)
        raise TypeError(message)

    seen = seen_marks()
    if seen is not None and _SCOPE not in seen:
        _record_native_result(mean_free_path, particle_radius, result)
    return result


def _record_native_result(path, radius, result):
    """Credit a nonempty finite native quotient, leaving overloads opaque."""
    from particula.citations._collection import _current, mark

    if _current() is None:
        return
    if _native_quotient(path, radius, result):
        mark(_SCOPE)


def _native_quotient(path, radius, result):
    """Whether the returned quotient represents finite native arithmetic."""
    for value in (path, radius):
        if type(value) is float or type(value) is np.float64:
            continue
        if type(value) is not np.ndarray or value.dtype.kind not in "fibu":
            return False
    # IEEE negative zero is a valid nonnegative input and can produce -inf.
    # Both extrema must be finite; neither reduction allocates a vector mask.
    return (
        np.size(result)
        and np.isfinite(np.max(result))
        and np.isfinite(np.min(result))
    )
