"""Fluid RMS fluctuation velocity calculation module."""

from contextvars import ContextVar
from typing import Union

import numpy as np
from numpy.typing import NDArray

from particula.gas._citations import gas_query
from particula.gas.properties.kolmogorov_module import get_kolmogorov_velocity
from particula.util.validate_inputs import validate_inputs

_NATIVE_VELOCITY = get_kolmogorov_velocity
_rms_dispatch: ContextVar[bool | None] = ContextVar(
    "rms_dispatch", default=None
)


@gas_query(
    "gas.turbulence.rms_velocity",
    "gas.turbulence.kolmogorov_velocity",
    dispatch=_rms_dispatch,
)
@validate_inputs(
    {
        "re_lambda": "positive",
        "kinematic_viscosity": "positive",
        "turbulent_dissipation": "positive",
    }
)
def get_fluid_rms_velocity(
    re_lambda: Union[float, NDArray[np.float64]],
    kinematic_viscosity: Union[float, NDArray[np.float64]],
    turbulent_dissipation: Union[float, NDArray[np.float64]],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the fluid RMS fluctuation velocity.

    The fluid root-mean-square (RMS) velocity fluctuation quantifies
    turbulence intensity in a fluid flow. It is calculated as:

    - u' = (R_λ^(1/2) v_K) / 15^(1/4)
        - u' is Fluid RMS fluctuation velocity [m/s]
        - R_λ (re_lambda) is Taylor-microscale Reynolds number [-]
        - v_K is Kolmogorov velocity scale, computed as v_K = (ν ε)^(1/4) [m/s]
        - ν (kinematic_viscosity) is Kinematic viscosity of the fluid [m²/s]
        - ε (turbulent_dissipation) is Turbulent energy dissipation rate [m²/s³]


    Args:
        re_lambda: Taylor-microscale Reynolds number [-]
        kinematic_viscosity: Kinematic viscosity of the fluid [m²/s]
        turbulent_dissipation: Rate of dissipation of turbulent kinetic
            energy [m²/s³]

    Returns:
        Fluid RMS fluctuation velocity [m/s]

    Examples:
        ``` py title="Example Usage"
        velocity = get_fluid_rms_velocity(500, 1.5e-5, 0.1)
        # Output (example): 0.39763536
        ```

        ``` py title="Example Usage with Array Input"
        velocity = get_fluid_rms_velocity(
            np.array([500, 600]),
            np.array([1.5e-5, 1.7e-5]),
            np.array([0.1, 0.12])
        )
        # Output (example): array([0.39763536, 0.47039246])
        ```

    References:
        - Ayala, Rosa and Wang (2008), Table 2, p. 39.
          https://doi.org/10.1088/1367-2630/10/7/075016
    """
    velocity = get_kolmogorov_velocity
    kolmogorov_velocity = velocity(kinematic_viscosity, turbulent_dissipation)
    result = (re_lambda**0.5 * kolmogorov_velocity) / (15**0.25)
    if _rms_dispatch.get() is not None:
        _rms_dispatch.set(velocity is _NATIVE_VELOCITY)
    return result
