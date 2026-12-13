"""Scientific controls for compact statistical particle observations."""

from contextlib import nullcontext

import numpy as np
import pytest
import warp as wp

from particula.dynamics import Dilution, DilutionStrategy
from particula.execution.analysis_io import load_analysis, save_analysis
from particula.execution.ccn_recording import CCNObserver, read_ccn_history
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.prepared_recording import PreparedObserver
from particula.execution.recording import Recorder
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.particles.properties.ccn import CCNConfig, evaluate_ccn
from particula.particles.statistical_observations import (
    get_counter_response,
    get_observation_nodes,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_mixture_fixture,
    _make_singleton_fixture,
)


def test_counter_channels():
    """Separate the two dry sizes despite water on the smaller particle."""
    particles = _fit_test_population(_make_singleton_fixture())
    response = get_counter_response(
        particles, [0, 150e-9, 1e-6], [[1, 0], [0, 0.8]], flow=[0.02, 0.1]
    )
    np.testing.assert_allclose(response, [[0.1, 0.04], [0, 0]], atol=0)
    with pytest.raises(ValueError, match="efficiency"):
        get_counter_response(particles, [0, 1], [1.2], flow=1)


@pytest.mark.parametrize("quadrature", ["rank", "subgroup"])
def test_fitted_observation_inventory(quadrature):
    """Neither fitted integration rule may lose water, dry mass or number."""
    source = _make_mixture_fixture()
    particles = _fit_test_population(source, capacity=8, attempts=0)
    nodes = get_observation_nodes(particles, quadrature=quadrature)
    np.testing.assert_allclose(
        nodes.population.sum(1), source.population.sum(1)
    )
    inventory = np.einsum("bs,bsm->bm", nodes.population, nodes.masses)
    fitted = np.column_stack(
        (particles.species_mass_inventory, particles.water_mass_inventory)
    )
    np.testing.assert_allclose(inventory, fitted, rtol=2e-12, atol=0)
    expected = np.einsum("bs,bsm->bm", source.population, source.masses)
    # Fitting stores dry fractions in float32. Integration above is float64.
    np.testing.assert_allclose(fitted, expected, rtol=3e-7, atol=0)


def test_bulk_history(tmp_path):
    """Preserve dry material and box order without inventing slot identity."""
    state = _build_test_aerosol(_fit_test_population(_make_singleton_fixture()))
    recorder = Recorder()
    recorder.record(0, state)
    path = tmp_path / "bulk.npz"
    save_analysis(
        recorder,
        path,
        configuration={},
        numerical_settings={},
        source_identity={},
    )
    history = load_analysis(path)
    assert history.metadata["science"]["dry_species"] == ["carbon", "sulfate"]
    np.testing.assert_allclose(history.arrays["number_density"], [[7.5, 0]])
    np.testing.assert_allclose(
        history.arrays["particle_mass_density"][0],
        [[12.5e-18, 7.5e-18], [0, 0]],
        rtol=1e-14,
        atol=0,
    )
    with pytest.raises(ValueError, match="persistent slots"):
        Recorder(["particle_masses"]).record(0, state)
    with pytest.raises(ValueError, match="water lane"):
        evaluate_ccn(
            state,
            CCNConfig(saturation_ratios=(1.01,), kappa=0.4, water_index=None),
        )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_statistical_history(backend, tmp_path):
    """Compare live reductions against independently diluted resolved slots."""
    if backend == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    source = _make_singleton_fixture()
    state = _build_test_aerosol(_fit_test_population(source, capacity=3))
    config = CCNConfig(
        saturation_ratios=(1.0001, 1.002, 1.01),
        water_index=2,
        material_kappa=(0.01, 0.6, 0),
    )
    expected = evaluate_ccn(_build_test_aerosol(source), config)
    loss = Dilution(DilutionStrategy(0.1))
    cpu = backend == "numpy"
    context = (
        nullcontext(CPUSimulation(state, loss, time_step=1))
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
        bulk = Recorder()
        observer = (
            None
            if cpu
            else PreparedObserver(owner, bulk, download="diagnostics")
        )
        ccn = CCNObserver(owner, config)
        for time in (0, 1):
            if time:
                if cpu:
                    owner.step(time)
                else:
                    owner.step()
            ccn.record()
            if observer is None:
                bulk.record(time, owner.snapshot())
            else:
                observer.record()
        ccn.save(tmp_path / "ccn")
        result = read_ccn_history(tmp_path / "ccn")
        assert result.metadata["distribution_type"] == "statistical_particle"
        scale = np.exp(-0.1 * np.arange(2))[:, None, None]
        np.testing.assert_allclose(
            result.arrays["equilibrium_ccn_number_concentration"],
            scale * expected.equilibrium_ccn_number_concentration,
            rtol=2e-13,
            atol=0,
        )
        np.testing.assert_allclose(
            bulk.arrays()["particle_mass_density"],
            scale * state.particles.species_mass_density,
            rtol=2e-13,
            atol=0,
        )


@pytest.mark.parametrize("backend", ["cpu", "cuda:0"])
def test_evolved_growth_observations(backend, tmp_path):
    """Keep dry mass and thresholds aligned when the solver puts water first."""
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
    )

    if backend == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    growth, state, _ = _make_case(
        compressed=True, water_index=0, pairs=((1, 0),)
    )
    ratios = (1.0002, 1.0015, 1.003)
    canonical = CCNConfig(
        saturation_ratios=ratios, water_index=1, material_kappa=(0.2, 0)
    )
    resident = CCNConfig(
        saturation_ratios=ratios, water_index=0, material_kappa=(0, 0.2)
    )
    with growth.prepare(state, device=backend, time_step=1e-4) as owner:
        bulk = Recorder()
        observer = PreparedObserver(owner, bulk, download="diagnostics")
        with pytest.raises(ValueError, match="solver water lane"):
            CCNObserver(owner, canonical)
        ccn = CCNObserver(owner, resident)
        owner.step()
        observer.record()
        ccn.record()
        snapshot = owner.snapshot()
        ccn.save(tmp_path / "growth")
    history = read_ccn_history(tmp_path / "growth")
    assert history.metadata["water_index"] == 0
    assert history.metadata["dry_species"] == ["organic"]
    assert history.metadata["quadrature"] == "flank"
    np.testing.assert_allclose(
        bulk.arrays()["particle_mass_density"][0],
        snapshot.particles.species_mass_density,
        rtol=1e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        history.arrays["equilibrium_ccn_number_concentration"][0],
        evaluate_ccn(snapshot, canonical).equilibrium_ccn_number_concentration,
        rtol=1e-12,
        atol=0,
    )


def test_statistical_lineage_rejection():
    """Unit statistical counts alone cannot establish persistent lineage."""
    from particula.execution.cohort import SeedCohort
    from particula.execution.crossings import DiameterCrossings

    source = _make_singleton_fixture()
    source.population[source.population > 0] = 1
    state = _build_test_aerosol(_fit_test_population(source))
    for observer in (SeedCohort(0, 1), DiameterCrossings()):
        with pytest.raises(ValueError, match="resolved"):
            observer._validate_batch(state)


def test_invalid_temperature_is_not_recorded():
    """A failed statistical observation must leave the history untouched."""
    state = _build_test_aerosol(_fit_test_population(_make_singleton_fixture()))
    recorder = Recorder(["temperature"])
    recorder.record(0, state)
    state.environment.temperature[0] = -40
    with pytest.raises(ValueError, match="temperature"):
        recorder.record(1, state)
    assert recorder.last_time == 0


def test_sparse_counter_channel():
    """One large particle must survive a smaller population above 2**53."""
    source = _make_singleton_fixture()
    source.population[0, :2] = [1e16, 1.0]
    fitted = _fit_test_population(source)
    result = get_counter_response(fitted, [150e-9, 1e-6], [1], flow=1)
    np.testing.assert_array_equal(result, [[2], [0]])


def test_counter_fitted_and_evolved():
    """Integrate a broad mixture before and after a growth step."""
    from particula.dynamics.condensation.tests.statistical_condensation_test import (
        _make_case,
    )

    growth, state, _ = _make_case(compressed=True, pairs=((1, 1),))
    edges = np.array([0.0, 110e-9, 1.0e-6])
    for step in range(2):
        if step:
            growth.execute(state, 1e-4)
        particles = state.particles
        cumulative = particles.get_distributions(0, edges, [1])["number"]
        response = get_counter_response(
            particles, edges, np.eye(2), flow=particles.volume
        )
        np.testing.assert_allclose(
            response[0], np.diff(cumulative), rtol=1e-13, atol=0
        )
