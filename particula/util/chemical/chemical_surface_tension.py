"""Module for calculating the surface tension of pure chemicals."""

from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula._citation_guard import unqualified

from ._capture import record_grid
from .thermo_import import Chemical


def get_chemical_surface_tension(
    chemical_identifier: str, temperature: Union[float, NDArray[np.float64]]
) -> NDArray[np.float64]:
    """Calculate the surface tension of a pure chemical in N/m.

    The calculation delegates to ``thermo.chemical.Chemical.SurfaceTension``,
    evaluated at the requested temperature(s):

    - σ = σ(T)
        - σ is the surface tension in newtons per metre (N/m),
        - T is the absolute temperature in kelvin (K).

    Check the correlation range and phase before interpreting the
    result as the tension of a liquid interface.

    Args:
        chemical_identifier: Identifier accepted by
            ``thermo.chemical.Chemical`` (name, CAS number, or formula).
        temperature: Scalar or array of temperatures in kelvin (K).

    Returns:
        Surface tension(s) in N/m with the same shape as ``temperature``.
            A scalar input returns a 0-d ``numpy.ndarray`` for consistency.

    Examples:
        ``` py title="Surface tension of water"
        import numpy as np
        from particula.util import get_chemical_surface_tension

        sigma = get_chemical_surface_tension("water", 298.15)
        temps = np.array([280.0, 298.15, 320.0])
        values = get_chemical_surface_tension("water", temps)
        ```

    References:
        - [Thermo Chemical](https://thermo.readthedocs.io/thermo.chemical.html)
    """
    result, temps = _evaluate(chemical_identifier, temperature)
    record_grid(
        "util.chemical.surface_tension",
        Chemical,
        chemical_identifier,
        temperature,
        temps,
        result,
    )
    return result


@unqualified
def _evaluate(chemical_identifier, temperature):
    """Isolate conversion and backend calls until the whole grid succeeds."""
    if Chemical is None:
        raise ImportError(
            "The 'thermo' package is required for surface tension. "
            'Please install it using pip install "particula[thermo]".'
        )

    temps = np.asarray(temperature, dtype=np.float64)
    chem = Chemical(chemical_identifier)

    result = np.vectorize(
        lambda T: chem.SurfaceTension(T=T),  # noqa: N803
        otypes=[np.float64],
    )(temps)
    return result, temps
