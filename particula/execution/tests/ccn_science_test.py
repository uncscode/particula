"""Analytical spectra and number budgets for synthetic CCN observations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from particula.dynamics import Dilution, DilutionStrategy
from particula.execution.ccn_recording import CCNObserver
from particula.execution.cpu_simulation import CPUSimulation
from particula.gpu.tests.cuda_availability import cuda_available
from particula.particles.properties.ccn import CCNConfig
from particula.particles.properties.tests.ccn_test import seed_boxes
from particula.particles.properties.tests.kohler_reference import (
    KELVIN_DIAMETER,
    forward_peak,
)
from particula.util.constants import GAS_CONSTANT

_NUMBER = "equilibrium_ccn_number_concentration"


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Exercise the resident implementation on each available backend."""
    if request.param == "numpy":
        return request.param
    wp = pytest.importorskip("warp")
    if request.param != "cpu" and not cuda_available(wp):
        pytest.skip("CUDA unavailable")
    return request.param


def _sample(state, device, config):
    process = Dilution(DilutionStrategy(0.2))
    if device == "numpy":
        observer = CCNObserver(
            CPUSimulation(state, process, time_step=1.0), config
        )
        observer.record()
        return observer.latest()
    with process.prepare(state, device=device, time_step=1.0) as owner:
        observer = CCNObserver(owner, config)
        observer.record()
        return observer.latest()


def test_fixed_observer_grid_keeps_box_lengths_and_setting_order():
    """Preserve a prescribed Kelvin length despite unequal box temperatures.

    Petters and Kreidenweis (2007), Eq. 6, κ=0,
    https://doi.org/10.5194/acp-7-1961-2007. Synthetic ln(S) values
    0.02, 0.01 and 0.025 divide each box's A independently. Only the
    99 nm cutoff splits the 98, 100 and 102 nm seeds.
    """
    config = CCNConfig(
        saturation_ratios=tuple(np.exp([0.02, 0.01, 0.025])),
        kappa=0.0,
        water_index=0,
        kelvin_diameter=(1.98e-9, 2.2e-9),
    )
    row = _sample(seed_boxes("discrete"), "numpy", config)
    assert_allclose(
        row["critical_dry_diameter"],
        1e-9 * np.array([[99, 198, 79.2], [110, 220, 88]]),
        rtol=3e-14,
        atol=0,
    )
    assert_array_equal(row[_NUMBER], [[9, 0, 10.5], [0, 0, 218]])


@pytest.mark.parametrize(
    "device",
    [
        "numpy",
        pytest.param("cpu", marks=pytest.mark.warp),
        pytest.param("cuda:0", marks=pytest.mark.warp),
    ],
    indirect=True,
)
def test_common_kappa_is_local_to_each_box(device):
    """Distinguish synthetic insoluble and soluble boxes at fixed A.

    Petters and Kreidenweis (2007), Eq. 6,
    https://doi.org/10.5194/acp-7-1961-2007. For κ=1 and dry volume
    fraction q=0.001 at the peak, stationarity gives A/D=3q/(1-q).
    Hence the dry cutoff is D/10=33.3A, below all three dry sizes.
    For κ=0, A/ln(S) exceeds all three. Allow rounding of S near unity.
    """
    ratio = 0.999 * np.exp(3 / 999)
    config = CCNConfig(
        saturation_ratios=(ratio,),
        kappa=(0.0, 1.0),
        water_index=0,
        kelvin_diameter=2.1e-9,
    )
    row = _sample(seed_boxes("discrete"), device, config)
    assert_allclose(
        row["critical_dry_diameter"],
        [[2.1e-9 / np.log(ratio)], [69.93e-9]],
        rtol=3e-13,
        atol=0,
    )
    assert_array_equal(row[_NUMBER], [[0], [218]])


@pytest.mark.warp
def test_live_thresholds_balance_kelvin_pressure(device):
    """Recover synthetic wettable-seed cutoffs in both temperature lanes.

    Petters and Kreidenweis (2007), Eq. 1 with unit water activity,
    https://doi.org/10.5194/acp-7-1961-2007. At threshold, RT ln(S)
    equals capillary work 4σ(M/ρ)/D in J/mol for each box and setting.
    """
    config = CCNConfig(
        saturation_ratios=(1.001, 1.004, 1.002),
        kappa=0.0,
        water_index=0,
        surface_tension=0.063,
        water_density=990.0,
        water_molar_mass=0.018,
    )
    row = _sample(seed_boxes("discrete"), device, config)
    chemical = (
        GAS_CONSTANT
        * np.array([[280.0], [300.0]])
        * np.log(config.saturation_ratios)
    )
    capillary = 4 * 0.063 * (0.018 / 990.0) / row["critical_dry_diameter"]
    assert_allclose(capillary, chemical, rtol=3e-14, atol=0)


@pytest.mark.warp
def test_reused_row_forgets_previously_activated_seeds(device):
    """A synthetic instantaneous spectrum has no residual count after cooling.

    Petters and Kreidenweis (2007), Eq. 1,
    https://doi.org/10.5194/acp-7-1961-2007. For κ=0 the threshold
    varies inversely with T. Choose ln(S) to put it at 100 nm at 290 K.
    At 300 K all three seeds qualify, at 280 K none do. The first
    observation must survive reuse of the single resident row.
    """
    state = seed_boxes("discrete")
    ratio = np.exp(4 * 0.072 * 0.01801528 / (GAS_CONSTANT * 997 * 290 * 100e-9))
    config = CCNConfig(saturation_ratios=(ratio,), kappa=0.0, water_index=0)
    process = Dilution(DilutionStrategy(0.2))
    with process.prepare(state, device=device, time_step=1.0) as owner:
        observer = CCNObserver(owner, config, batch_size=1)
        observer.record()
        owner.update_environment(temperature=[280.0, 280.0])
        owner.run(1)
        observer.record()
        assert_array_equal(
            observer.arrays()[_NUMBER], [[[0], [218]], [[0], [0]]]
        )


@pytest.mark.warp
def test_dry_cut_excludes_interior_water_lane(device):
    """Exclude synthetic liquid coatings and pure water from seed volume.

    Petters and Kreidenweis (2007), Eqs. 4–6,
    https://doi.org/10.5194/acp-7-1961-2007. Each dry component alone
    has diameter at most 102/∛2 nm. Adding both dry volumes puts only
    the 102 nm seed above A/ln(S)=101 nm. Even the smallest wet sphere
    exceeds that diameter if liquid is included.
    """
    state = seed_boxes("discrete")
    p = state.particles
    p.masses[:] = p.masses[..., [1, 0, 2]]
    p.density[:] = p.density[[1, 0, 2]]
    config = CCNConfig(
        saturation_ratios=(1.02,),
        kappa=0.0,
        water_index=1,
        kelvin_diameter=101e-9 * np.log(1.02),
    )
    assert_array_equal(_sample(state, device, config)[_NUMBER], [[5.5], [82]])


@pytest.mark.warp
def test_dry_volume_mixing_resolves_each_activation_step(device):
    """Bracket three synthetic activation steps using the forward wet curve.

    Petters and Kreidenweis (2007), Eqs. 6–7,
    https://doi.org/10.5194/acp-7-1961-2007. Equal 100 nm dry sizes
    with 1/4, 1/2 and 3/4 soluble volume have κ=0.3, 0.6 and 0.9.
    Maximize ln(S) over wet size independently of the inverse solver.
    The ±1e-6 relative margins in ln(S) exceed the numerical peak error
    but separate the jumps from each other and from mass weighting.
    """
    state = seed_boxes("discrete")
    p = state.particles
    fractions = np.array([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]])
    p.masses[:, :3, 1:] = np.pi / 6 * (100e-9) ** 3 * fractions * p.density[1:]
    grid = np.linspace(-20, 20, 321)
    peaks = np.array([forward_peak(100e-9, k, grid) for k in (0.9, 0.6, 0.3)])
    settings = np.exp(peaks[:, None] * [1 - 1e-6, 1 + 1e-6])
    config = CCNConfig(
        saturation_ratios=tuple(settings.ravel()),
        material_kappa=(0.0, 0.0, 1.2),
        water_index=0,
        kelvin_diameter=KELVIN_DIAMETER,
    )
    assert_array_equal(
        _sample(state, device, config)[_NUMBER],
        [[0, 5.5, 5.5, 9, 9, 10.5], [0, 82, 82, 156, 156, 218]],
    )


@pytest.mark.warp
def test_count_includes_ties_with_fractional_weights(device):
    """Count synthetic ties once with their full represented weights.

    Petters and Kreidenweis (2007), Eq. 6, κ=0,
    https://doi.org/10.5194/acp-7-1961-2007. At A/ln(S)=100 nm,
    the 100 nm tie and the 102 nm seed qualify. Split a sphere of
    diameter A/ln(S) equally by dry volume. A second seed smaller
    by 1e-10 relative lies well beyond cube-root rounding error.
    """
    state = seed_boxes("discrete")
    p = state.particles
    p.masses[:, 1, 1:] = np.pi / 12 * (100e-9) ** 3 * p.density[1:]
    p.masses[:, 0, 1:] = p.masses[:, 1, 1:] * (1 - 1e-10) ** 3
    p.population[:, :3] = [[100.0, 0.25, 1.5], [200.0, 2.5, 0.75]]
    config = CCNConfig(
        saturation_ratios=(1.02,),
        kappa=0.0,
        kelvin_diameter=100e-9 * np.log(1.02),
        water_index=0,
    )
    assert_array_equal(
        _sample(state, device, config)[_NUMBER], [[0.875], [6.5]]
    )


@pytest.mark.warp
def test_resampling_air_preserves_each_cumulative_density(device):
    """Changing synthetic sample volume at fixed density preserves m⁻³.

    Petters and Kreidenweis (2007), Eq. 6, κ=0,
    https://doi.org/10.5194/acp-7-1961-2007. Cutoffs of 99 and 101 nm
    admit the last two dry sizes and then only the largest. The smaller
    sample has one quarter as many of each and one quarter the air volume.
    """
    state = seed_boxes("discrete")
    state.particles.population[1] = state.particles.population[0] / 4
    config = CCNConfig(
        saturation_ratios=tuple(np.exp(2e-9 / np.array([99e-9, 101e-9]))),
        kappa=0.0,
        kelvin_diameter=2e-9,
        water_index=0,
    )
    assert_array_equal(
        _sample(state, device, config)[_NUMBER], [[9, 5.5], [9, 5.5]]
    )
