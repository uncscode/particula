"""Calculate the effective refractive index of a two-solute mixture.

To be removed, likely particula_beta only. -kyle
"""

from typing import Union

import numpy as np

from particula._citation_guard import native_real, seen_marks, unqualified


def get_effective_refractive_index(
    m_zero: Union[float, complex],
    m_one: Union[float, complex],
    volume_zero: float,
    volume_one: float,
) -> Union[float, complex]:
    """Calculate the effective refractive index of a two-solute mixture.

    This helper averages (m - 1) / (m + 2) by volume, using the refractive
    index m directly.
    - r_eff = (v0 / (v0 + v1)) * ((m0 - 1) / (m0 + 2)) +
              (v1 / (v0 + v1)) * ((m1 - 1) / (m1 + 2))
        - r_eff is the volume-weighted average of the transformed indices,
        - m0, m1 are the refractive indices of each solute,
        - v0, v1 are the volumes of each solute.

    Then the resulting refractive index is:
    - n_eff = (2 × r_eff + 1) / (1 - r_eff).

    Args:
        m_zero: Refractive index of solute 0 (float or complex).
        m_one: Refractive index of solute 1 (float or complex).
        volume_zero: Volume of solute 0.
        volume_one: Volume of solute 1.

    Returns:
        Effective refractive index of the mixture (float or complex).

    Examples:
        ``` py title="Mix components in a 2:1 volume ratio"
        import particula as par
        n_mix = par.util.get_effective_refractive_index(1.33, 1.50, 2.0, 1.0)
        print(f"{n_mix:.5f}")
        # Output: 1.38480
        ```

    References:
        - For background on refractive index and density, see Y. Liu &
          P. H. Daum, "Relationship of refractive index to mass
          density and self-consistency mixing rules for multicomponent
          mixtures like ambient aerosols," Journal of Aerosol Science,
          vol. 39(11), pp. 974–986, 2008.
          DOI: 10.1016/j.jaerosci.2008.06.006
        - Wikipedia contributors, "Refractive index," Wikipedia.
    """
    result, total = _mix(m_zero, m_one, volume_zero, volume_one)
    if seen_marks() is not None and (
        all(_finite_index(m) for m in (m_zero, m_one, result))
        and all(
            native_real(v)
            and type(v) is not np.ndarray
            and (type(v) is int or np.isfinite(v))
            and v > 0
            for v in (volume_zero, volume_one, total)
        )
    ):
        from particula.citations._collection import mark

        mark("util.mixing.direct_index")
    return result


def _finite_index(value):
    """Restrict evidence to ordinary real and complex scalars."""
    if type(value) is int:
        return True
    return (
        (native_real(value) and type(value) is not np.ndarray)
        or type(value) is complex
        or type(value) is np.complex64
        or type(value) is np.complex128
        or type(value) is np.clongdouble
    ) and np.isfinite(value)


@unqualified
def _mix(m_zero, m_one, volume_zero, volume_one):
    """Keep arithmetic callbacks out of the caller's citation report."""
    volume_total = volume_zero + volume_one
    r_effective = volume_zero / volume_total * (m_zero - 1) / (
        m_zero + 2
    ) + volume_one / volume_total * (m_one - 1) / (m_one + 2)

    # convert to refractive index
    return (2 * r_effective + 1) / (1 - r_effective), volume_total
