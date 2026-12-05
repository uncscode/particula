"""Calculates the Gibbs free energy of mixing for a binary solution."""

from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from particula.activity._compat import _deprecated_alias
from particula.util.machine_limit import get_safe_log


def get_gibbs_free_energy_of_mixing(
    organic_mole_fraction: NDArray[np.float64],
    gibbs_mix: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute ideal and real Gibbs free energy of mixing.

    Args:
        organic_mole_fraction: Mole fraction of the organic component.
            Values should be between 0 and 1.
        gibbs_mix: Gibbs free energy of mixing (non-ideal contribution).

    Returns:
        Tuple containing:
            gibbs_ideal: Ideal Gibbs free energy of mixing.
            gibbs_real: Real Gibbs free energy of mixing (ideal + mix).

    Examples:
        >>> import numpy as np
        >>> from particula.activity.gibbs import get_gibbs_free_energy_of_mixing
        >>> x_org = np.array([0.2, 0.5, 0.8])
        >>> g_mix = np.array([0.1, 0.2, 0.1])
        >>> g_ideal, g_real = get_gibbs_free_energy_of_mixing(x_org, g_mix)
        >>> g_ideal.shape, g_real.shape
        ((3,), (3,))
    """
    gibbs_ideal = (1 - organic_mole_fraction) * get_safe_log(
        1 - organic_mole_fraction
    ) + organic_mole_fraction * get_safe_log(organic_mole_fraction)
    gibbs_real = gibbs_ideal + gibbs_mix
    return gibbs_ideal, gibbs_real


# Compatibility aliases scheduled for removal in Particula 0.5.0.
gibbs_free_energy = _deprecated_alias(
    "gibbs_free_energy", get_gibbs_free_energy_of_mixing
)
gibbs_free_engery = _deprecated_alias(
    "gibbs_free_engery", get_gibbs_free_energy_of_mixing
)
