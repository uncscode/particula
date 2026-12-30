"""Calculates the Gibbs free energy of mixing for a binary solution."""

from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from particula.activity._capture import activity_query
from particula.activity._compat import _deprecated_alias
from particula.util.machine_limit import get_safe_log


@activity_query("activity.gibbs")
def get_gibbs_free_energy_of_mixing(
    organic_mole_fraction: NDArray[np.float64],
    gibbs_mix: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute dimensionless molar Gibbs energies of mixing for one liquid.

    The reference states are the pure liquids at the same temperature and
    pressure. Multiply either result by RT to recover joules per mole of
    mixture, with R in J/(mol K) and T in kelvin.

    Args:
        organic_mole_fraction: Organic mole fraction from 0 to 1.
        gibbs_mix: Excess molar Gibbs energy divided by RT (dimensionless).
            Its shape must broadcast with the organic mole fraction.

    Returns:
        The ideal mixing energy at each input composition and the total
        mixing energy (ideal plus excess) at the broadcast shape, both
        divided by RT.

    References:
        DeVoe, H. (2020). Thermodynamics and Chemistry, 2nd ed., version 10,
        Eqs. 11.1.8 and 11.1.14.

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


# Deprecated compatibility aliases
gibbs_free_energy = _deprecated_alias(
    "gibbs_free_energy", get_gibbs_free_energy_of_mixing
)
gibbs_free_engery = _deprecated_alias(
    "gibbs_free_engery", get_gibbs_free_energy_of_mixing
)
