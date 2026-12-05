"""Particula activity sub-package.

Provides Binary Activity Thermodynamics (BAT) helpers for organic–water
thermodynamics. Public APIs cover BAT activity coefficients, Gibbs mixing
weights, ratio conversions, and phase-separation diagnostics derived from
Gorkowski, Preston, and Zuend (2019). The package re-exports constants and
helper routines to simplify imports and keep validation consistent.

References:
    Gorkowski, K., Preston, T. C., & Zuend, A. (2019).
    Relative-humidity-dependent organic aerosol thermodynamics via an
    efficient reduced-complexity model. Atmospheric Chemistry and Physics.
    https://doi.org/10.5194/acp-19-13383-2019
"""

from particula.activity.activity_coefficients import (
    bat_activity_coefficients,
    get_bat_activity_coefficients,
)
from particula.activity.bat_blending import (
    bat_blending_weights,
    get_bat_blending_weights,
)
from particula.activity.bat_coefficients import (
    G19_FIT_HIGH,
    G19_FIT_LOW,
    G19_FIT_MID,
    FitValues,
    coefficients_c,
    get_bat_fit_coefficient,
)
from particula.activity.convert_functional_group import (
    convert_to_oh_equivalent,
    get_bat_hydroxyl_equivalent_descriptors,
)
from particula.activity.gibbs import (
    get_gibbs_free_energy_of_mixing,
    gibbs_free_energy,
)
from particula.activity.gibbs_mixing import (
    get_bat_excess_gibbs_energy_and_derivative,
    get_blended_bat_excess_gibbs_energy_and_derivative,
    gibbs_mix_weight,
    gibbs_of_mixing,
)
from particula.activity.phase_separation import (
    MIN_SPREAD_IN_AW,
    Q_ALPHA_AT_1PHASE_AW,
    find_phase_sep_index,
    find_phase_separation,
    get_activity_phase_separation_indices,
    get_bat_alpha_phase_fraction,
    get_binary_phase_separation,
    get_organic_water_miscibility_threshold,
    organic_water_single_phase,
    q_alpha,
)
from particula.activity.ratio import (
    from_molar_mass_ratio,
    get_molar_mass_from_ratio,
    get_molar_mass_ratio,
    to_molar_mass_ratio,
)

__all__ = [
    # Activity and Gibbs energy
    "get_bat_activity_coefficients",
    "get_bat_excess_gibbs_energy_and_derivative",
    "get_blended_bat_excess_gibbs_energy_and_derivative",
    "get_gibbs_free_energy_of_mixing",
    # BAT fit
    "get_bat_blending_weights",
    "get_bat_fit_coefficient",
    "FitValues",
    "G19_FIT_LOW",
    "G19_FIT_MID",
    "G19_FIT_HIGH",
    # Phase separation
    "get_activity_phase_separation_indices",
    "get_binary_phase_separation",
    "get_organic_water_miscibility_threshold",
    "get_bat_alpha_phase_fraction",
    "MIN_SPREAD_IN_AW",
    "Q_ALPHA_AT_1PHASE_AW",
    # Conversions
    "get_bat_hydroxyl_equivalent_descriptors",
    "get_molar_mass_from_ratio",
    "get_molar_mass_ratio",
    # Compatibility aliases scheduled for removal in 0.5.0
    "bat_activity_coefficients",
    "bat_blending_weights",
    "coefficients_c",
    "convert_to_oh_equivalent",
    "find_phase_sep_index",
    "find_phase_separation",
    "from_molar_mass_ratio",
    "gibbs_free_energy",
    "gibbs_mix_weight",
    "gibbs_of_mixing",
    "organic_water_single_phase",
    "q_alpha",
    "to_molar_mass_ratio",
]
