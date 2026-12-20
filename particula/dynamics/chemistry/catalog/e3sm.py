"""Forward peroxynitric acid formation in E3SM v3.0.0 EAM only.

The pp_chemuci_linozv3_mam5_vbs generator assigns HO2NO2f to reaction 54.
See mo_setrxt.F90:128-148, mozart/mo_jpl.F90:32-36 and mo_adjrxt.F90:50,97
under https://github.com/E3SM-Project/E3SM/tree/v3.0.0/components/eam/src/chemistry
and share/util/shr_const_mod.F90:24 in the same release.
"""

from dataclasses import dataclass
from math import log10

from particula.util.constants import AVOGADRO_NUMBER

HO2NO2_LOCK = "e097f03f93196d936398117971fc6a1a55b33a49995c925fb1afc507cfbbed22"
# Reproduce the host's rounded J/K value, not the modern SI constant.
_HOST_BOLTZMANN = 1.38065e-23


@dataclass(frozen=True)
class HO2NO2Rate:
    """Low limit (cm⁶ molecule⁻² s⁻¹) and effective bimolecular rate.

    The high limit and effective coefficient use cm³ molecule⁻¹ s⁻¹.
    Reduced pressure and broadening are dimensionless.
    """

    air_molecules_cm3: float
    low: float
    high: float
    reduced_pressure: float
    broadening: float
    effective: float

    @property
    def m3_per_mol_s(self) -> float:
        """Coefficient for NO2 and HO2 in mol/m³, collider already included."""
        return self.effective * (AVOGADRO_NUMBER * 1e-6)


def ho2no2_rate(*, temperature_k: float, pressure_pa: float) -> HO2NO2Rate:
    """Evaluate only the pinned forward coefficient for a total air bath.

    Args:
        temperature_k: Absolute temperature in K, 220 to 320 inclusive.
        pressure_pa: Total pressure in Pa, 100 to 10⁷ inclusive.

    Returns:
        Separate limits, collider density, falloff terms and coefficient.
        Bounds delimit numerical checks, not physical validity.

    Raises:
        ValueError: Conditions outside the scalar comparison domain.
    """
    if (
        not isinstance(temperature_k, (int, float))
        or not 220 <= temperature_k <= 320
    ):
        raise ValueError("temperature_k must be a scalar in [220, 320]")
    if (
        not isinstance(pressure_pa, (int, float))
        or not 100 <= pressure_pa <= 1e7
    ):
        raise ValueError("pressure_pa must be a scalar in [100, 1e7]")
    temperature_k, pressure_pa = float(temperature_k), float(pressure_pa)
    air = pressure_pa * 1e-6 / (_HOST_BOLTZMANN * temperature_k)
    ratio = 300 / temperature_k
    low = 1.90e-31 * ratio**3.4
    high = 4.00e-12 * ratio**0.3
    reduced = low * air / high
    broadening = 0.6 ** (1 / (1 + log10(reduced) ** 2))
    effective = high * reduced / (1 + reduced) * broadening
    return HO2NO2Rate(air, low, high, reduced, broadening, effective)
