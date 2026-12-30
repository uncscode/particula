"""Selected gas rates in E3SM v3.0.0 EAM only.

The pp_chemuci_linozv3_mam5_vbs generator assigns HO2NO2f to reaction 54.
See mo_setrxt.F90:128-148, mozart/mo_jpl.F90:33-37 and mo_adjrxt.F90:50,97
under https://github.com/E3SM-Project/E3SM/tree/v3.0.0/components/eam/src/chemistry
and share/util/shr_const_mod.F90:24 in the same release.
"""

from dataclasses import dataclass
from math import exp, log10

import numpy as np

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


_Scalar = float | np.floating | np.integer


def _condition(value: _Scalar, name: str, low: float, high: float) -> float:
    """Check real scalar bounds before narrowing to the solver precision."""
    if isinstance(value, np.generic) and value.dtype.kind in "iuf":
        value = value.item()
    if (
        isinstance(value, (int, float, np.floating))
        and not isinstance(value, bool)
        and low <= value <= high
    ):
        return float(value)
    raise ValueError(f"{name} must be a finite scalar in [{low}, {high}]")


def ho2no2_rate(*, temperature_k: _Scalar, pressure_pa: _Scalar) -> HO2NO2Rate:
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
    temperature_k = _condition(temperature_k, "temperature_k", 220, 320)
    pressure_pa = _condition(pressure_pa, "pressure_pa", 100, 10_000_000)
    air = _air_density(temperature_k, pressure_pa)
    ratio = 300 / temperature_k
    low = 1.90e-31 * ratio**3.4
    high = 4.00e-12 * ratio**0.3
    reduced = low * air / high
    broadening = 0.6 ** (1 / (1 + log10(reduced) ** 2))
    effective = high * reduced / (1 + reduced) * broadening
    return HO2NO2Rate(air, low, high, reduced, broadening, effective)


# Exact catalog 1.0.0 selections. Pair order follows the canonical lock.
HO2_SELF_LOCKS = {
    "eccbb32211f0b1a25a4daf108edc2edd858d5d9507f6bf948ca54c6c8264aa88": (
        "uci4",
    ),
    "4d3e79e21ed517919beeba26994ffbaeae2f055721a4485ca28923c3c8faf955": (
        "uci5",
    ),
    "a32f902792bcda6dd8e3a556bc78a720a310cf7071bd436924d8f8ca6b1d4ed9": (
        "uci4",
        "uci5",
    ),
}


def _air_density(temperature_k, pressure_pa):
    """Total EAM air molecules per cm³ at the current T and P."""
    return pressure_pa * 1e-6 / (_HOST_BOLTZMANN * temperature_k)


def ho2_self_rates(
    *,
    temperature_k: _Scalar,
    pressure_pa: _Scalar,
    water_molecules_cm3: _Scalar,
) -> dict[str, float]:
    """Evaluate EAM HO₂ self-reaction terms in cm³ molecule⁻¹ s⁻¹.

    E3SM v3.0.0 mo_setrxt.F90:87–89, llnl_O1D_to_2OH_adj.F90:166–173
    and mo_prod_loss.F90:163,175. The air collider is included once.
    Each event consumes two HO₂ molecules. The bounds match the EAM
    box comparison domain and do not establish atmospheric validity.

    Args:
        temperature_k: Absolute temperature in K, 220 to 320.
        pressure_pa: Total air pressure in Pa, 100 to 10⁷.
        water_molecules_cm3: Prescribed water vapor in molecules/cm³.

    Returns:
        Effective coefficients keyed by uci4 and uci5, before summing.

    Raises:
        ValueError: Invalid conditions or water exceeding total air.
    """
    t = _condition(temperature_k, "temperature_k", 220, 320)
    p = _condition(pressure_pa, "pressure_pa", 100, 10_000_000)
    air = _air_density(t, p)
    water = _condition(water_molecules_cm3, "water_molecules_cm3", 0, air)
    factor = 1 + 1.4e-21 * water * exp(2200 / t)
    return {
        "uci4": factor * 2.1e-33 * exp(920 / t) * air,
        "uci5": factor * 3e-13 * exp(460 / t),
    }


_NATIVE_FALLOFF = ho2no2_rate
_NATIVE_SELF = ho2_self_rates
_NATIVE_AIR = _air_density
_NATIVE_RATE = HO2NO2Rate
_NATIVE_CONVERSION = HO2NO2Rate.m3_per_mol_s
