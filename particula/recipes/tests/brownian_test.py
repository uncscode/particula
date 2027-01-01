"""Discrete tutorial parity, physical inventories and convergence."""

import json
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

import particula as par
from particula.execution.analysis_io import load_analysis
from particula.recipes import resolve_simulation, run_simulation, save_aerosol

RECIPE = Path(__file__).with_name("simulation.json").read_bytes()


def _initial(volume, bins=150, extra=0):
    radii = np.logspace(-8, -5 + 3 * extra / (bins - 1), bins + extra)
    density = par.particles.get_lognormal_pmf_distribution(
        x_values=radii,
        mode=np.array([80e-9]),
        geometric_standard_deviation=np.array([1.5]),
        number_of_particles=np.array([1e10]),
    )
    return par.Aerosol(
        particles=par.particles.create_particle_data_from_radii(
            radii=radii,
            population=density * volume,
            distribution_type="discrete",
            density=1000.0,
            volume=volume,
        ),
        gas=par.gas.GasData(
            name=["carrier"],
            molar_mass=np.array([0.02897]),
            partitioning=np.array([False]),
            concentration=np.zeros((1, 1)),
        ),
        environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
    )


def direct_history(state, per_second=10):
    """Advance the supplied state in place and sample each whole second."""
    strategy = (
        par.dynamics.BrownianCoagulationBuilder()
        .set_distribution_type("discrete")
        .build()
    )
    process = par.dynamics.Coagulation(strategy, algorithm_mode="optimized")
    rows = []
    for step in range(10 * per_second + 1):
        if step:
            process.execute(state, time_step=1 / per_second, sub_steps=1)
        if step % per_second == 0:
            particles = state.particles
            mass_density = particles.species_mass_density.copy()
            rows.append(
                {
                    "time": step / per_second,
                    "volume": particles.volume.copy(),
                    "particle_population": particles.population.copy(),
                    "particle_masses": particles.masses.copy(),
                    "number_density": particles.number_density.copy(),
                    "particle_mass_density": mass_density,
                }
            )
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def _inventories(arrays):
    """Reconstruct number and material mass per m³ of sampled air."""
    counts = arrays["particle_population"]
    volume = arrays["volume"]
    mass = (counts * arrays["particle_masses"][..., 0]).sum(axis=-1)
    return counts.sum(axis=-1) / volume, mass / volume


def check_tutorial_history(result, expected):
    """Require all native rows, named axes, SI units and fixture-only bounds."""
    assert result.metadata["time_unit"] == "s"
    box = ["time", "box"]
    assert result.metadata["science"]["observables"] == {
        "volume": {"axes": box, "unit": "m^3"},
        "particle_population": {"axes": [*box, "slot"], "unit": "count"},
        "particle_masses": {"axes": [*box, "slot", "material"], "unit": "kg"},
        "number_density": {"axes": box, "unit": "m^-3"},
        "particle_mass_density": {
            "axes": [*box, "material"],
            "unit": "kg m^-3",
        },
    }
    arrays = result.arrays
    assert arrays.keys() == expected.keys()
    for key, reference in expected.items():
        npt.assert_array_equal(arrays[key], reference, strict=True, err_msg=key)
    number, mass = _inventories(arrays)
    npt.assert_allclose(number, arrays["number_density"], rtol=1e-14, atol=0)
    npt.assert_allclose(
        mass, arrays["particle_mass_density"][..., 0], rtol=1e-14, atol=0
    )
    npt.assert_allclose(number[0], 1e10, rtol=1e-14, atol=0)
    assert 7e-5 < 1 - number[-1, 0] / number[0, 0] < 7.3e-5
    # Fixture-specific discretization envelope, see the recipe guide.
    assert np.max(abs(mass / mass[0] - 1)) < 5.1e-8
    return number, mass


def _direct(state, per_second=10):
    """Provide the raw count and mass histories used by Compute tests."""
    history = direct_history(state, per_second)
    return history["particle_population"], history["particle_masses"]


def test_two_volumes(tmp_path):
    """Compare each archive row to direct stepping and independent reductions."""
    histories = []
    for volume in (0.25, 0.5):
        state = _initial(volume)
        binding = tmp_path / "initial"
        output = tmp_path / "history"
        save_aerosol(state, binding)
        resolved = resolve_simulation(RECIPE, aerosol=binding)
        expected = direct_history(state)
        run_simulation(RECIPE, aerosol=binding, output=output)
        result = load_analysis(output)
        arrays = result.arrays
        assert (
            sum(a.nbytes for a in arrays.values())
            == resolved.output_bytes
            == 11 * 304 * 8
        )
        metadata = result.metadata
        assert metadata["configuration"] == json.loads(resolved.canonical_json)
        assert (
            metadata["source_identity"]["simulation_sha256"] == resolved.sha256
        )
        assert metadata["package_version"] == par.__version__
        assert metadata["numerical_settings"] == {
            "backend": "cpu_native",
            "device": "cpu",
            "steps": 100,
            "time_step_s": 0.1,
            "sub_steps": 1,
            "root_seed": None,
            "algorithm_mode": "optimized",
        }
        npt.assert_array_equal(arrays["time"], np.arange(11))
        npt.assert_array_equal(arrays["volume"], volume)
        number, mass = check_tutorial_history(result, expected)
        counts = arrays["particle_population"]
        histories.append((counts / volume, number, mass))
        rho = metadata["science"]["material_density_kg_m3"][0]
        r = np.cbrt(
            3 * arrays["particle_masses"][-1, 0, :, 0] / (4 * np.pi * rho)
        )
        for bins in (32, 64):
            hist, _ = np.histogram(
                r,
                bins=np.geomspace(r.min(), r.max(), bins + 1),
                weights=arrays["particle_population"][-1, 0] / volume,
            )
            npt.assert_allclose(hist.sum(), number[-1], rtol=1e-14, atol=0)
    for first, second in zip(*histories, strict=True):
        npt.assert_array_equal(first, second)


@pytest.mark.slow
def test_discretization_envelope():
    """Separate log-grid, upper cutoff and time errors at common seconds."""

    def series(bins=150, extra=0, rate=10):
        history = direct_history(_initial(0.25, bins, extra), rate)
        return np.array(_inventories(history))

    baseline = series()
    drift = [
        abs(h[1, -1, 0] / h[1, 0, 0] - 1)
        for h in (baseline, series(299), series(597))
    ]
    for coarse, fine in zip(drift[:-1], drift[1:], strict=True):
        # Halving the log spacing quarters the error for this smooth peak.
        assert 0.24 < fine / coarse < 0.26
    npt.assert_allclose(series(extra=50), baseline, rtol=7e-10, atol=0)
    half, quarter = series(rate=20), series(rate=40)
    for i, tolerance in enumerate((5e-11, 2e-12)):
        npt.assert_allclose(quarter[i], baseline[i], rtol=tolerance, atol=0)
        assert np.max(abs(quarter[i] - half[i])) < np.max(
            abs(half[i] - baseline[i])
        )


def test_output_budget(tmp_path):
    """Reject a large slot history before building any pair kernels."""
    binding = tmp_path / "initial"
    save_aerosol(_initial(0.25), binding)
    config = json.loads(RECIPE)
    config["integration"]["steps"] = 500000
    with pytest.raises(ValueError, match="64 MiB"):
        resolve_simulation(json.dumps(config), aerosol=binding)


def test_sparse_observations_preserve_work_estimate(tmp_path):
    """Equal history sizes can conceal very different amounts of work."""
    binding = tmp_path / "initial"
    save_aerosol(_initial(0.25), binding)
    config = json.loads(RECIPE)
    config["observations"]["every_steps"] = 1_000_000
    short = resolve_simulation(json.dumps(config), aerosol=binding)
    config["integration"]["steps"] = 1_000_000
    config["processes"][0]["sub_steps"] = 10_000
    long = resolve_simulation(json.dumps(config), aerosol=binding)
    assert short.output_bytes == long.output_bytes == 4864
    assert (short.total_substeps, short.slot_pair_steps) == (100, 2_250_000)
    assert (long.total_substeps, long.slot_pair_steps) == (10**10, 225 * 10**12)
