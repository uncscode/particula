"""Concentric sphere limits, spectral closure and statistical observations."""

from contextlib import nullcontext

import numpy as np
import pytest
import warp as wp
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.statistical_heating import get_statistical_heating
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.optical_recording import (
    OpticalHistory,
    OpticalObserver,
    read_optical_history,
)
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.optics.mie import get_mie_efficiencies
from particula.optics.solar import SolarInput
from particula.optics.state import OpticalConfig, population_optics
from particula.optics.surface import lambertian_surface
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_resolved_population,
    _make_singleton_fixture,
)

WAVE = np.array([450e-9, 650e-9])
CONFIG = OpticalConfig(WAVE, species_index=[[1.85 + 0.5j, 1.5, 1.33]] * 2)


def _sphere(size, fraction):
    """Return a single coated sphere in unit air volume at 500 nm."""
    volume = 4 * np.pi / 3 * (size * 500e-9 / (2 * np.pi)) ** 3
    return _make_resolved_population(
        [[[1400 * volume * fraction, 1800 * volume * (1 - fraction), 0]]],
        [[1]],
        [[0]],
        [1.0],
    )


def test_invisible_shell():
    """An index-matched coating must leave the bare core cross sections."""
    particles = _sphere(3.2, 0.125)
    config = OpticalConfig([500e-9], species_index=[[1.85 + 0.5j, 1, 1]])
    optics = population_optics(particles, config, core_material=0)
    radius = 1.6 * 500e-9 / (2 * np.pi)
    reference = get_mie_efficiencies(radius, 500e-9, 1.85 + 0.5j)
    for field in ("extinction", "scattering", "absorption", "backscatter"):
        np.testing.assert_allclose(
            getattr(optics, field),
            np.pi * radius**2 * getattr(reference, field),
            rtol=2e-12,
            atol=0,
        )
    np.testing.assert_allclose(
        optics.asymmetry, reference.asymmetry, rtol=2e-12
    )


def test_coated_rayleigh_limit():
    """Check both cross sections against the electrostatic coated dipole."""
    size = 0.001
    fraction = 0.3
    particles = _sphere(size, fraction)
    core, shell = 1.8 + 0.4j, 1.5 + 0.01j
    config = OpticalConfig([500e-9], species_index=[[core, shell, 1]])
    optics = population_optics(particles, config, core_material=0)
    contrast = fraction * (core**2 - shell**2) / (core**2 + 2 * shell**2)
    dielectric = shell**2 * (1 + 2 * contrast) / (1 - contrast)
    dipole = (dielectric - 1) / (dielectric + 2)
    area = np.pi * (size * 500e-9 / (2 * np.pi)) ** 2
    np.testing.assert_allclose(
        optics.scattering,
        area * 8 / 3 * size**4 * abs(dipole) ** 2,
        rtol=3e-6,
        atol=0,
    )
    np.testing.assert_allclose(
        optics.absorption, area * 4 * size * dipole.imag, rtol=3e-6, atol=0
    )


@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_pure_spheres(fraction):
    """Both vanishing layers recover the homogeneous native calculation."""
    source = _sphere(2, fraction)
    fitted = _fit_test_population(source)
    expected = population_optics(source, CONFIG)
    for actual, reference in zip(
        population_optics(fitted, CONFIG, core_material=0),
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=0)


@pytest.mark.parametrize("quadrature", ["rank", "subgroup"])
def test_layer_heating(quadrature):
    """Close the absorbed energy budget with a clear top and a turbid base."""
    source = _make_singleton_fixture()
    source.population *= 1e9
    particles = _fit_test_population(source)
    particles.box_ids = (21, 9)
    capacity = np.array([1210.0, 800.0])
    args = (
        particles,
        CONFIG,
        SolarInput(WAVE, 0.7, 2e9, 0.0),
        lambertian_surface(WAVE, 0.1),
    )
    result = get_statistical_heating(
        *args,
        interface_height=[2200, 1200, 0],
        layer_box_ids=(9, 21),
        heat_capacity=capacity,
        core_material=0,
        statistical_quadrature=quadrature,
    )
    flux = result.flux
    assert result.temperature_rate[0] > 0
    assert result.temperature_rate[1] == pytest.approx(0, abs=1e-16)
    state = _build_test_aerosol(particles)
    owner = CPUSimulation(
        state, Dilution(DilutionStrategy(0.1)), time_step=10.0
    )
    owner.update_statistical_forcing(
        temperature=state.environment.temperature
        + result.temperature_rate * 10.0
    )
    owner.step(10.0)
    updated = owner.snapshot().environment.temperature
    assert updated[0] > state.environment.temperature[0]
    assert updated[1] == state.environment.temperature[1]
    total = flux.integrate(flux.net_down[0] - flux.net_down[-1])
    np.testing.assert_allclose(
        (result.temperature_rate * capacity) @ [1200.0, 1000.0],
        total,
        rtol=2e-13,
    )
    with pytest.raises(ValueError, match="each physical box"):
        get_statistical_heating(
            *args,
            interface_height=[2200, 1200, 0],
            layer_box_ids=(9, 9),
            heat_capacity=capacity,
        )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_statistical_optical_history(backend, tmp_path):
    """Match live optical history to independently diluted wet particles."""
    if backend == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    source = _make_singleton_fixture()
    state = _build_test_aerosol(_fit_test_population(source, capacity=3))
    loss = Dilution(DilutionStrategy(0.1))
    cpu = backend == "numpy"
    path = tmp_path / "optical.sqlite"
    context = (
        nullcontext(CPUSimulation(state, loss, time_step=1.0))
        if cpu
        else loss.prepare(
            state,
            device=backend,
            time_step=1.0,
            statistical_coupling=StatisticalCoupling(),
            statistical_capacity=8,
        )
    )
    with context as owner:
        history = OpticalHistory(
            path, CONFIG, variables=("extinction", "absorption")
        )
        observer = OpticalObserver(
            owner,
            history,
            batch_size=2,
            particle_tile=8,
            coefficient_capacity=64,
        )
        observer.record()
        if cpu:
            owner.step(1.0)
        else:
            owner.step()
        observer.record()
        observer.flush()
    [(metadata, rows)] = list(read_optical_history(path))
    assert metadata["distribution"] == "statistical_particle"
    expected = population_optics(source, CONFIG)
    for field in ("extinction", "absorption"):
        np.testing.assert_allclose(
            rows[field],
            np.exp(-0.1 * np.arange(2))[:, None, None]
            * getattr(expected, field),
            rtol=2e-10,
            atol=0,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_resident_column(device):
    """Observe live, diluted nodes with reversed layer-to-box ordering."""
    from particula.optics.column import SpectralColumn
    from particula.optics.gpu.shortwave_resident import ResidentShortwave
    from particula.optics.radiative_transfer import solve_shortwave

    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    source = _make_singleton_fixture()
    source.population *= 1e9
    state = _build_test_aerosol(_fit_test_population(source, capacity=3))
    loss = Dilution(DilutionStrategy(0.1))
    sun = SolarInput(WAVE, 0.7, 2e9, 0.0)
    surface = lambertian_surface(WAVE, 0.1)
    layers = SpectralColumn.from_population(
        WAVE, [2200, 1200, 0], population_optics(source, CONFIG), [1, 0]
    )
    with loss.prepare(
        state,
        device=device,
        time_step=1.0,
        statistical_capacity=8,
        statistical_coupling=StatisticalCoupling(),
    ) as owner:
        radiation = ResidentShortwave(
            owner,
            CONFIG,
            layers.scaled(0.0),
            sun,
            surface,
            box_indices=[[1, 0]],
            streams=4,
            coefficient_capacity=64,
            particle_tile=8,
        )
        owner.step()
        radiation.enqueue()
        (result,) = radiation.download()
    expected = solve_shortwave(
        layers.scaled(np.exp(-0.1)), sun, surface, streams=4
    )
    np.testing.assert_allclose(
        result.net_down, expected.net_down, rtol=2e-8, atol=0
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fixed_node_adjoint(device):
    """The derivative with respect to a node density is its cross section."""
    from particula.optics.gpu.inverse import BulkOpticsAdjoint
    from particula.particles.statistical_observations import (
        get_observation_nodes,
    )
    from particula.particles.tests.statistical_particle_data_test import (
        _make_mixture_fixture,
    )

    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    fitted = _fit_test_population(
        _make_mixture_fixture(), capacity=8, attempts=0
    )
    nodes = get_observation_nodes(fitted, quadrature="subgroup")
    radii = nodes.radii
    density = nodes.population / nodes.volume[:, None]
    index = np.full_like(radii, 1.55 + 0.02j, dtype=complex)
    workspace = BulkOpticsAdjoint(
        radii.shape, [550e-9], device=device, particle_tile=8
    )
    options = {"dtype": wp.float64, "device": device, "requires_grad": True}
    weights = wp.array(density, **options)
    radius = wp.array(radii, **options)
    optical = wp.array(
        np.stack([index.real, index.imag], axis=-1),
        dtype=wp.vec2d,
        device=device,
        requires_grad=True,
    )
    with wp.Tape() as tape:
        bulk = workspace.evaluate(radius, optical, weights, tape=tape)
    tape.backward(
        grads={
            bulk: wp.array([[1.0, 0.0, 0.0]], dtype=wp.float64, device=device)
        }
    )
    reference = get_mie_efficiencies(radii, 550e-9, index)
    np.testing.assert_allclose(
        weights.grad.numpy(),
        np.pi * radii**2 * reference.extinction,
        rtol=1e-9,
        atol=0,
    )


def test_optical_history_rejects_reordered_boxes(tmp_path):
    """Disallow appending matching array shapes with a different box order."""
    state = _build_test_aerosol(_fit_test_population(_make_singleton_fixture()))
    history = OpticalHistory(tmp_path / "state.sqlite", CONFIG)
    loss = Dilution(DilutionStrategy(0.1))
    owner = CPUSimulation(state, loss, time_step=1.0)
    first = OpticalObserver(owner, history)
    first.record()
    first.flush()
    state.particles.box_ids = (1, 0)
    with pytest.raises(ValueError, match="layout has changed"):
        OpticalObserver(CPUSimulation(state, loss, time_step=1.0), history)


def test_coating_domain():
    """Large coated particles must not silently use the homogeneous solver."""
    with pytest.raises(ValueError, match="outside supported domain"):
        population_optics(_sphere(80, 0.5), CONFIG, core_material=0)
    fitted = _fit_test_population(_make_singleton_fixture())
    with pytest.raises(ValueError, match="dry material"):
        population_optics(fitted, CONFIG, core_material=2)


def test_tiny_core_large_shell():
    """Small-core high multipoles converge to the finite pure-shell limit."""
    source = _sphere(40.0, (1e-4 / 40.0) ** 3)
    config = OpticalConfig([500e-9], species_index=[[1.8 + 0.4j, 1.5, 1.33]])
    coated = population_optics(source, config, core_material=0)
    pure = population_optics(_sphere(40.0, 0.0), config)
    for key in ("extinction", "scattering", "asymmetry"):
        np.testing.assert_allclose(
            getattr(coated, key), getattr(pure, key), rtol=2e-11, atol=0
        )


def test_core_shell_occupancy():
    """Ignore idle geometry but require positive volume on occupied nodes."""
    source = _make_singleton_fixture()
    expected = population_optics(source, CONFIG, core_material=0)
    source.masses[0, 2] = 1e-9
    actual = population_optics(source, CONFIG, core_material=0)
    np.testing.assert_array_equal(actual.extinction, expected.extinction)
    source.masses[0, 0] = 0
    with pytest.raises(ValueError, match="positive active material volume"):
        population_optics(source, CONFIG, core_material=0)


@pytest.mark.parametrize("core", [None, 0])
def test_streaming_spectral_reduction(core):
    """Compare multiple wavelength and node tiles with a single reduction."""
    from particula.optics.core_shell import _get_core_shell_optics
    from particula.particles.statistical_observations import (
        get_observation_nodes,
    )
    from particula.particles.tests.statistical_particle_data_test import (
        _make_mixture_fixture,
    )

    sample = _fit_test_population(
        _make_mixture_fixture(), capacity=8, attempts=0
    )
    nodes = get_observation_nodes(sample)
    wave = np.linspace(400e-9, 800e-9, 35)
    assert nodes.n_particles > 32
    config = OpticalConfig(
        wave, species_index=np.tile([1.85 + 0.5j, 1.5, 1.33], (len(wave), 1))
    )
    actual = population_optics(sample, config, core_material=core)
    expected = (
        population_optics(nodes, config)
        if core is None
        else _get_core_shell_optics(nodes, config, core)
    )
    for tiled, full in zip(actual, expected, strict=True):
        np.testing.assert_allclose(tiled, full, rtol=5e-13, atol=0)


@pytest.mark.parametrize(("size", "index"), [(8, 1.85 + 0.5j), (60, 1.5)])
def test_matched_layers_are_homogeneous(size, index):
    """Optically identical layers have no inner interface or coating limit."""
    source = _sphere(size, 0.5)
    # Water is absent. Its different index cannot create an interface.
    config = OpticalConfig([500e-9], species_index=[[index, index, 1.33]])
    reference = population_optics(
        source, OpticalConfig([500e-9], particle_index=index)
    )
    actual = population_optics(source, config, core_material=0)
    for observed, expected in zip(actual, reference, strict=True):
        np.testing.assert_allclose(observed, expected, rtol=2e-13, atol=0)


def test_shell_absorption_at_limit():
    """A pure shell exactly at the attenuation limit remains admissible."""
    config = OpticalConfig([500e-9], species_index=[[1.4, 1.85 + 0.5j, 1.33]])
    result = population_optics(_sphere(6, 0.5), config, core_material=0)
    assert 0 < result.absorption.item() < result.extinction.item()
