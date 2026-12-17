"""Synthetic equilibrium checks from named material masses to CCN spectra."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from particula.execution.analysis_io import AnalysisResult
from particula.particles.activity_strategies import (
    ActivityIdealMolar,
    ActivityKappaParameter,
)
from particula.particles.properties.ccn import (
    CCNConfig,
    evaluate_ccn,
    evaluate_ccn_history,
)
from particula.particles.properties.tests.ccn_test import seed_boxes
from particula.util.constants import GAS_CONSTANT


def test_named_activities_retain_unreported_solute():
    """Recover ideal mole fractions in requested order in each synthetic drop.

    Petters and Kreidenweis (2007), §2.2, Raoult's law,
    https://doi.org/10.5194/acp-7-1961-2007. Each mole fraction includes
    the unreported middle material in its denominator. The two boxes
    contain the same compositions in opposite order at different masses.
    """
    molar_mass = np.array([0.018, 0.1, 0.15])  # kg/mol
    moles = 1e-18 * np.array([[[1, 2, 5], [6, 3, 1]], [[12, 6, 2], [2, 4, 10]]])
    actual = ActivityIdealMolar(molar_mass).activities_at_temperature(
        moles * molar_mass,
        [[280], [300]],
        ["B", "water"],
        material_names=["water", "A", "B"],
    )
    assert_allclose(
        actual,
        [[[5 / 8, 1 / 8], [0.1, 0.6]], [[0.1, 0.6], [5 / 8, 1 / 8]]],
        rtol=2e-15,
        atol=0,
    )


def test_flat_water_pressures_follow_local_saturation():
    """Apply the planar limit to synthetic drops at two temperatures.

    Petters and Kreidenweis (2007), Eqs. 1–3,
    https://doi.org/10.5194/acp-7-1961-2007. At zero curvature p = a_w p*.
    Solute volumes (2, 1) weighted by κ give one unit of equivalent water.
    Three units of liquid therefore give a_w = 3/4, pure water gives one.
    The prescribed saturation pressures are illustrative Pa values.
    """
    density = np.array([1500.0, 1000.0, 2000.0])
    model = ActivityKappaParameter(
        kappa=np.array([0.2, 0.0, 0.6]),
        density=density,
        molar_mass=np.array([0.1, 0.018, 0.15]),
        water_index=1,
    )
    volumes = 1e-21 * np.array([[[2, 3, 1], [0, 3, 0]], [[0, 3, 0], [2, 3, 1]]])
    pressure = model.partial_pressures_at_temperature(
        volumes * density,
        [[280], [300]],
        ["water"],
        [[[1000]], [[3600]]],
        material_names=["A", "water", "B"],
    )
    assert_allclose(
        pressure, [[[750], [1000]], [[3600], [2700]]], rtol=2e-15, atol=0
    )


def test_kelvin_product_balances_capillary_work():
    """Match capillary work per mole for synthetic constant fluid properties.

    Petters and Kreidenweis (2007), Eq. 1,
    https://doi.org/10.5194/acp-7-1961-2007. For a sphere d(area)/dV = 2/r.
    Multiplying the resulting pressure by molar volume gives RT A/(2r)
    in J/mol, where A is a diameter length, not a radius.
    """
    config = CCNConfig(
        saturation_ratios=(1.002,),
        water_index=None,
        kappa=0.0,
        surface_tension=0.06,
        water_density=960.0,
        water_molar_mass=0.018,
    )
    radius = 50e-9
    work = GAS_CONSTANT * config.kelvin_temperature_product / (2 * radius)
    assert_allclose(
        work, (2 * 0.06 / radius) * (0.018 / 960), rtol=2e-15, atol=0
    )


def test_equal_dry_sizes_straddle_the_composition_barrier():
    """Separate mixed and insoluble synthetic seeds of identical dry size.

    Petters and Kreidenweis (2007), Eqs. 6–7,
    https://doi.org/10.5194/acp-7-1961-2007. For κ=1 write q=(Dd/D)^3.
    Setting d ln(S)/dD to zero gives A/D = 3q/(1-q). At q=0.001 and
    A=2.1 nm this gives D=699.3 nm and Dd=69.93 nm. For κ=0 the barrier
    is at Dd=A/ln(S). Both diameters scale with A. Only the middle
    seed activates, with κ=1 from 80% soluble dry volume at κ=1.25.
    Its soluble mass fraction would instead be 16/19.
    """
    state = seed_boxes("discrete")
    p = state.particles
    dry = np.pi / 6 * (100e-9) ** 3
    p.masses[:, :3, 1:] = dry * p.density[1:] * [[1, 0], [0.2, 0.8], [1, 0]]
    ratio = 0.999 * np.exp(3 / 999)
    result = evaluate_ccn(
        state,
        CCNConfig(
            saturation_ratios=(ratio,),
            water_index=0,
            kelvin_diameter=(2.1e-9, 2.4e-9),
            material_kappa=(0.0, 0.0, 1.25),
        ),
    )
    first, second = np.array([2.1e-9, 2.4e-9]) / np.log(ratio)
    # Allow amplification of rounding in S through the small ln(S).
    assert_allclose(
        result.critical_dry_diameter[:, :3, 0],
        [[first, 69.93e-9, first], [second, 79.92e-9, second]],
        rtol=3e-13,
        atol=0,
    )
    assert np.isnan(result.critical_dry_diameter[:, 3:]).all()
    assert_array_equal(
        result.equilibrium_ccn_number_concentration, [[3.5], [74]]
    )


def test_legacy_discrete_history_preserves_density_as_air_volume_changes():
    """Treat synthetic historical discrete concentrations as already in m⁻³.

    Petters and Kreidenweis (2007), Eq. 6, insoluble limit,
    https://doi.org/10.5194/acp-7-1961-2007. A/ln(S)=99 nm selects
    the 100 and 102 nm bins. Their densities add directly at each time,
    since converting to counts and back cancels the local sample volume.
    """
    p = seed_boxes("discrete").particles
    history = AnalysisResult(
        metadata={
            "science": {
                "distribution_type": "discrete",
                "material_density_kg_m3": p.density.tolist(),
            }
        },
        arrays={
            "particle_masses": np.stack([p.masses, p.masses]),
            "volume": np.array([[2.0, 0.5], [0.25, 4.0]]),
            "particle_concentration": np.array(
                [
                    [[3, 7, 11, 13, 0], [31, 37, 41, 43, 0]],
                    [[1, 2, 3, 4, 0], [5, 6, 7, 8, 0]],
                ],
                dtype=float,
            ),
        },
    )
    config = CCNConfig(
        saturation_ratios=(1.02,),
        water_index=0,
        kappa=0.0,
        kelvin_diameter=99e-9 * np.log(1.02),
    )
    result = evaluate_ccn_history(history, config)
    assert_array_equal(
        result.equilibrium_ccn_number_concentration, [[[18], [78]], [[5], [13]]]
    )
