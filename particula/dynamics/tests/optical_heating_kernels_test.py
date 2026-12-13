"""Local scientific checks of the resident optical-heating kernels."""

# ruff: noqa: E402
# mypy: disable-error-code="valid-type,index"

from functools import partial

import numpy as np
import numpy.testing as npt
import pytest

wp = pytest.importorskip("warp")

from particula.dynamics.optical_heating_gpu import (
    _absorbed_power,
    _Balance,
    _BoxEnergy,
    _fourth,
    _optical_config,
    _publish,
    _Settings,
    _stage_box,
    _stage_particle,
    _temperature_root,
    _terms,
)
from particula.gpu.warp_types import WarpParticleData

pytestmark = pytest.mark.warp

# Materialize nonbinary decimal inputs at full precision on the host.
_FREEZING_K = wp.constant(wp.float64(273.15))
_PROJECTED_AREA = wp.constant(wp.float64(2e-10))


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    """Exercise the same native kernels on each available backend."""
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.fixture
def array(device):
    """Create double-precision inputs on the tested backend."""
    return partial(wp.array, dtype=wp.float64, device=device)


@wp.kernel(module="unique")
def _evaluate_fourth(temperature: wp.array(dtype=wp.float64)):
    i = wp.tid()
    temperature[i] = _fourth(temperature[i])


@wp.kernel(module="unique")
def _evaluate_terms(
    balances: wp.array(dtype=_Balance),
    output: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    loss, energy = _terms(_FREEZING_K, balances[i])
    output[i, 0] = loss
    output[i, 1] = energy[2]


@wp.kernel(module="unique")
def _evaluate_power(
    irradiance: wp.array(dtype=wp.float64),
    efficiencies: wp.array2d(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
    output: wp.array2d(dtype=wp.float64),
):
    box, slot = wp.tid()
    output[box, slot] = _absorbed_power(
        box, slot, 2, _PROJECTED_AREA, irradiance, efficiencies, status
    )


@wp.kernel(module="unique")
def _evaluate_root(
    balance: _Balance,
    absorbed: wp.array(dtype=wp.float64),
    output: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    output[i] = _temperature_root(balance, absorbed[i])


def test_thermal_emission_scales_as_absolute_temperature_to_fourth(
    device, array
):
    """Blackbody exitance scales by 16 when absolute temperature doubles.

    OpenStax (2016), University Physics Vol. 2, §1.6, gives the
    Stefan–Boltzmann law. Both synthetic temperatures are in kelvin,
    and the check isolates the power law from surface area and emissivity.
    https://openstax.org/books/university-physics-volume-2/pages/1-6-mechanisms-of-heat-transfer
    """
    temperature = array([150.0, 300.0])
    wp.launch(_evaluate_fourth, 2, inputs=[temperature], device=device)
    cold, hot = temperature.numpy()
    assert cold > 0
    assert hot / cold == 16.0


def test_evaporation_stops_at_saturation_and_cannot_exceed_inventory(
    device, array
):
    """The one-way model bounds liquid loss and charges latent heat per kg.

    Buck Research Instruments (2009), CR-1A manual, Appendix 1, gives a pure-water
    saturation pressure of 611.21 Pa at 0 °C. The synthetic pressure-to-density
    factor is chosen to give 0.004 kg/m³ at that temperature. At doubled
    saturation there is no loss. In dry air the finite liquid stock clips
    the proposal, and at partial saturation ideal dilution gives 1 ng.
    https://www.hygrometers.com/wp-content/uploads/CR-1A-users-manual-2009-12.pdf#page=21
    """
    balances = []
    for vapor, water in [(0.008, 4e-12), (0.0, 1e-12), (0.003, 4e-12)]:
        balance = _Balance()
        balance.water = water
        balance.saturation_to_density = 0.004 * 273.15 / 611.21
        balance.gas_vapor = vapor
        balance.transfer = 1e-9
        balance.latent_heat = 2.44e6
        balances.append(balance)
    packed = wp.array(balances, dtype=_Balance, device=device)
    output = array(np.zeros((3, 2)))
    wp.launch(_evaluate_terms, 3, inputs=[packed, output], device=device)
    losses = np.array([0.0, 1e-12, 1e-12])
    expected = np.column_stack((losses, 2.44e6 * losses))
    npt.assert_allclose(output.numpy(), expected, rtol=3e-14, atol=0)


def test_absorbed_power_uses_band_absorption_and_local_particle(device, array):
    """In optically thin light, sum irradiance times absorption cross section.

    Bohren and Huffman (1998), §3.4, define the absorption cross section
    as absorbed power divided by incident irradiance. Synthetic irradiances of 2 and 10
    W/m² and a projected area of 2e-10 m² isolate Q_abs in each band.
    https://doi.org/10.1002/9783527618156.ch3
    """
    irradiance = array([2.0, 10.0])
    # Case order is box, wavelength, then slot. Extinction is deliberately
    # larger than absorption and a failed optical case occurs in one slot.
    absorption = np.arange(1, 9) / 10
    efficiencies = array(
        np.column_stack((absorption + 0.3, np.full(8, 0.3), absorption))
    )
    status = wp.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=wp.int32, device=device)
    output = array(np.zeros((2, 2)))
    wp.launch(
        _evaluate_power,
        (2, 2),
        inputs=[irradiance, efficiencies, status, output],
        device=device,
    )
    npt.assert_allclose(
        output.numpy(), [[6.4e-10, 8.8e-10], [1.6e-9, -1]], rtol=3e-15, atol=0
    )


def test_temperature_root_has_sensible_only_increment_and_domain(device, array):
    """A synthetic isolated heat capacity gives T_new = T_old + energy/C.

    This is the first-law limit with evaporation, radiation and conductive
    exchange switched off. The supplied J per particle require roots above
    and below the admitted liquid-model interval in the last two cases.
    """
    balance = _Balance()
    balance.heat_capacity = 4e-12
    balance.old_temperature = 290
    absorbed = array([0.0, 80e-12, -80e-12, 400e-12])
    output = array(np.zeros(4))
    wp.launch(
        _evaluate_root, 4, inputs=[balance, absorbed, output], device=device
    )
    npt.assert_allclose(output.numpy(), [290, 310, -1, -1], rtol=0, atol=6e-14)


def test_optical_config_retains_spectral_absorption_index():
    """Positive imaginary index gives increasing bulk intensity attenuation.

    Bohren and Huffman (1998), Eq. 2.52, relate the imaginary refractive
    index to attenuation of a plane wave. A synthetic constant real index
    and unequal imaginary indices give the specified inverse e-folding
    depths through alpha = 4 pi Im(n) / wavelength.
    https://doi.org/10.1002/9783527618156.ch2
    """
    config = _optical_config(
        '{"index_type":"species","medium_index":1.0,'
        '"wavelength_m":[4e-7, 8e-7],"index_real":[[1.5, 1.5],[1.5, 1.5]],'
        '"index_imag":[[0.01, 0.04],[0.04, 0.08]]}'
    )
    index = np.asarray(config.species_index)
    wavelength = np.asarray(config.wavelength)[:, None]
    alpha = 4 * np.pi * index.imag / wavelength
    npt.assert_allclose(
        alpha / (np.pi * 1e5), [[1, 4], [2, 4]], rtol=3e-15, atol=0
    )


def test_particle_stage_uses_spherical_conductance(device, array):
    """For a synthetic dry sphere, steady radial heat flow scales with radius.

    Integrate Fourier's law from the sphere surface to a far-field bath,
    using 1/(4 pi r²) for the local area inverse. The resulting continuum
    conductance is 4 pi k r in W/K. Balance that loss with the sensible
    cooling of two dry solute spheres with known initial temperatures.
    """
    radii = np.array([4e-6, 8e-6])
    masses = (4 / 3) * np.pi * 1600 * radii**3
    particles = WarpParticleData()
    particles.masses = array(np.stack([masses, np.zeros(2)], axis=-1)[None])
    particles.population = array([[2.0, 5.0]])
    particles.density = array([1600.0, 997.0])
    settings = _Settings()
    settings.cp_solute = 1500
    settings.cp_water = 4180
    settings.conductivity = 0.025
    settings.radiation_temperature = 298
    step = 2e-3
    output = array(np.zeros((1, 2, 8)))
    failure = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _stage_particle,
        (1, 2),
        inputs=[
            particles,
            array([[0.0, 0.0]]),
            array([0.05, 0.018]),
            array([298.0]),
            array([[320.0, 320.0]]),
            settings,
            1,
            1,
            step,
            array([0.0]),
            array(radii[None]),
            array(np.zeros((2, 3))),
            wp.zeros(2, dtype=wp.int32, device=device),
            output,
            failure,
        ],
        device=device,
    )
    assert failure.numpy()[0] == 0
    heat_capacity = masses * 1500
    conductance = step * np.pi * 0.1 * radii
    rise = 22 / (1 + conductance / heat_capacity)
    staged = output.numpy()[0]
    # One float64 ulp near 300 K plus rounding in the analytic solution.
    npt.assert_allclose(staged[:, 1], 298 + rise, rtol=0, atol=6e-14)
    npt.assert_allclose(staged[:, 4], conductance * rise, rtol=3e-13, atol=0)


def _ledger(array, values):
    result = _BoxEnergy()
    for label, channel in zip(
        ("absorbed", "conduction", "radiation", "latent", "sensible"),
        values,
        strict=True,
    ):
        setattr(result, label, array(channel))
    return result


def test_box_stage_adds_volume_weighted_signed_energy(device, array):
    """A box sums its existing energy and number-density weighted increments.

    Two synthetic active slots represent 2 and 5 particles in half a cubic
    metre. The zero-population slot contributes nothing.
    Ledger channels are signed per-particle joules and may cancel.
    """
    particles = WarpParticleData()
    particles.masses = array([[[3e-12], [6e-12], [0.0]]])
    particles.population = array([[2.0, 5.0, 0.0]])
    ledger = _ledger(array, [[v * 1e-6] for v in [4, 7, -2, 3, 1]])
    proposed = array(
        [
            [
                [2e-12, 0, 0, 8e-7, 3e-7, -2e-7, 5e-7, 2e-7],
                [3e-12, 0, 0, 6e-7, -2e-7, 3e-7, 2e-7, 3e-7],
                [0, 0, 0, 99, 99, 99, 99, 99],
            ]
        ]
    )
    output = array(np.zeros((1, 6)))
    failure = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        _stage_box,
        1,
        inputs=[
            particles,
            array([[6e-11]]),
            ledger,
            array([[4, 10, 0]]),
            1,
            0,
            0,
            proposed,
            output,
            failure,
        ],
        device=device,
    )
    assert failure.numpy()[0] == 0
    npt.assert_allclose(
        output.numpy()[0],
        [9.4e-11, 13.2e-6, 6.2e-6, 0.2e-6, 7e-6, 4.8e-6],
        rtol=2e-14,
        atol=0,
    )


def test_publish_preserves_total_water_in_mapped_lanes(device, array):
    """Publish exactly the accepted two-phase water budget in mapped lanes.

    In the synthetic half-cubic-metre box, two particles each release
    1e-12 kg, so the gas gains 4e-12 kg/m³. The nonvolatile solute and
    unmapped gas inventory are invariant by independent species balance.
    """
    particles = WarpParticleData()
    particles.masses = array([[[5e-12, 3e-12]]])
    particles.population = array([[2.0]])
    gas = array([[7e-12, 11e-12]])
    temperature = array([[298.0]])
    power = array([[0.0]])
    ledger = _ledger(array, [[0.0]] * 5)
    wp.launch(
        _publish,
        (1, 1),
        inputs=[
            particles,
            gas,
            temperature,
            power,
            ledger,
            1,
            1,
            array([[[2e-12, 300.0, 4e-8, 0, 0, 0, 0, 0]]]),
            array([[15e-12, 8e-12, 1e-12, 2e-12, 3e-12, 2e-12]]),
            wp.zeros(1, dtype=wp.int32, device=device),
        ],
        device=device,
    )
    solute, liquid = particles.masses.numpy()[0, 0]
    inert, vapor = gas.numpy()[0]
    assert solute == 5e-12
    assert inert == 7e-12
    assert 4 * liquid + vapor == pytest.approx(23e-12, rel=3e-15, abs=0)
    assert liquid == 2e-12
    assert vapor == 15e-12
