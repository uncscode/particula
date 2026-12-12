"""Native statistical storage and numerical qualification fixtures."""

import numpy as np
import pytest
from particula import AerosolBuilder
from particula.dynamics import Dilution
from particula.dynamics.dilution import DilutionStrategy
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData, StatisticalParticleData
from particula.particles.statistical_archive import (
    _pack_statistical_state,
    load_statistical_particles,
    save_statistical_particles,
)


def _make_resolved_population(masses, weights, charges, volumes):
    """Build a resolved fixture with two dry species and a liquid water column.

    Args:
        masses: Array (boxes, slots, three materials) in kg per member.
        weights: Physical count per source slot.
        charges: Signed elementary charges per member.
        volumes: Represented air volume (m³) per box.

    Returns:
        Tagged CPU particle data for the supplied boxes.
    """
    return ParticleData(
        masses=np.asarray(masses, dtype=float),
        population=np.asarray(weights, dtype=float),
        charge=np.asarray(charges, dtype=float),
        density=np.array([1400.0, 1800.0, 1000.0]),
        volume=np.asarray(volumes, dtype=float),
        distribution_type="particle_resolved",
    )


def _make_singleton_fixture():
    """Provide two occupied unequal-weight slots and a completely empty box."""
    member_masses = (
        np.array(
            [
                [[2, 0, 1], [1, 3, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            ]
        )
        * 1.0e-18
    )
    return _make_resolved_population(
        member_masses,
        [[2.5, 1.25, 0], [0, 0, 0]],
        [[1, -2, 0], [0, 0, 0]],
        [0.5, 2.0],
    )


def _fit_test_population(source, **kwargs):
    """Fit a fixture using carbon and sulfate as the dry material columns.

    Args:
        source: Resolved test population with water in column two.
        **kwargs: Additional fit options forwarded to from_resolved.

    Returns:
        Native statistical population fitted from the supplied boxes.
    """
    return StatisticalParticleData.from_resolved(
        source, species=("carbon", "sulfate"), water_index=2, **kwargs
    )


def _build_test_aerosol(data):
    """Construct the native aggregate used in process admission checks.

    Args:
        data: CPU particle population defining the number of boxes.

    Returns:
        Aerosol holding the supplied population by identity.
    """
    box_count = data.n_boxes
    gas = GasData(
        name=["vapor"],
        molar_mass=np.array([0.1]),
        concentration=np.zeros((box_count, 1)),
        partitioning=np.ones(1, dtype=bool),
    )
    environment = EnvironmentData(
        temperature=np.full(box_count, 290.0),
        pressure=np.full(box_count, 1e5),
        saturation_ratio=np.ones((box_count, 1)),
    )
    return (
        AerosolBuilder()
        .set_particles(data)
        .set_gas(gas)
        .set_environment(environment)
        .build()
    )


def test_exact_ownership_bulk_cdfs_and_guards():
    """Check composition, extensive counts, empty boxes and process rejection."""
    source = _make_singleton_fixture()
    population = _fit_test_population(source, capacity=2, buffer_capacity=1)
    np.testing.assert_allclose(
        population.water_mass_inventory, [2.5e-18, 0.0], rtol=1e-15, atol=0
    )
    np.testing.assert_array_equal(population.charge_inventory, [0.0, 0.0])
    aerosol = _build_test_aerosol(population)
    assert aerosol.particles is population
    np.testing.assert_array_equal(
        population.population, [[2.5, 1.25, 0], [0, 0, 0]]
    )
    np.testing.assert_array_equal(population.number_density, [7.5, 0])
    expected = source.population[0] @ source.masses[0, :, :2]
    np.testing.assert_allclose(
        population.species_mass_inventory,
        [expected, [0.0, 0.0]],
        rtol=1e-15,
        atol=0,
    )
    curves = population.get_distributions(0, [0, 1], [0, 0.3, 1])
    np.testing.assert_array_equal(curves["number"], [0, 3.75])
    np.testing.assert_allclose(
        curves["species_by_fraction"],
        [[0, 1.25e-18, expected[0]], [0, 0, expected[1]]],
        rtol=1e-15,
        atol=0,
    )
    assert np.isnan(population.get_mass_weighted_diameter()[1])
    sample = population.materialize(0, seed=2)
    np.testing.assert_array_equal(sample.masses, source.masses[:1, :2])
    assert population.materialize(1, seed=2).n_particles == 0
    replacement = population.copy()
    aerosol.particles = replacement
    assert aerosol.particles is replacement
    replacement.volume[0] = 0
    with pytest.raises(ValueError, match="volume"):
        aerosol.particles = replacement
    aerosol.particles = population
    Dilution(DilutionStrategy(1.0)).execute(aerosol, 1.0)
    np.testing.assert_allclose(
        aerosol.particles.population.sum(), 3.75 * np.exp(-1)
    )
    np.testing.assert_array_equal(
        source.population, [[2.5, 1.25, 0], [0, 0, 0]]
    )


def _make_mixture_fixture():
    """Build a continuous two-material population with known source masses."""
    rng = np.random.default_rng(2311)
    member_count = 96
    dry = 1e-18 * rng.uniform(0.98, 1.02, member_count)
    fraction = rng.uniform(0.03, 0.97, member_count)
    masses = np.stack(
        [
            dry * fraction,
            dry * (1 - fraction),
            rng.uniform(0, 2e-20, member_count),
        ],
        axis=-1,
    )
    return _make_resolved_population(
        masses[None],
        np.ones((1, member_count)),
        np.zeros((1, member_count)),
        [0.8],
    )


def test_compressed_inventory_draw_and_integrals():
    """Compare closed inventories, analytic CDF endpoints and seeded draws."""
    original = _make_mixture_fixture()
    population = _fit_test_population(original, capacity=8, attempts=20)
    box = population.boxes[0]
    assert len(box.weight) == 8
    np.testing.assert_array_equal(box.packet["free"].dtype, np.dtype("float32"))
    np.testing.assert_allclose(
        population.species_mass_inventory,
        original.species_mass_inventory[:, :2],
        rtol=3e-7,
        atol=0,
    )
    draws = population.materialize(0, seed=23)
    np.testing.assert_array_equal(
        draws.masses, population.materialize(0, seed=23).masses
    )
    np.testing.assert_array_equal(box.rng, [0, 0])
    np.testing.assert_allclose(
        draws.species_mass_inventory[0, :2],
        population.species_mass_inventory[0],
        rtol=2e-11,
        atol=0,
    )
    np.testing.assert_allclose(
        draws.species_mass_inventory[0, 2],
        original.species_mass_inventory[0, 2],
        rtol=2e-11,
        atol=0,
    )
    curves = population.get_distributions(0, [0, 1], np.linspace(0, 1, 81))
    np.testing.assert_allclose(curves["number"], [0, 96])
    for name in ("species_by_fraction", "species_by_size"):
        np.testing.assert_allclose(
            curves[name][:, -1],
            population.species_mass_inventory[0],
            rtol=1e-12,
            atol=0,
        )
        assert (np.diff(curves[name], axis=1) >= -1.0e-30).all()
    assert population.get_mass_weighted_diameter()[0] == pytest.approx(
        np.average(
            np.cbrt(
                6
                / np.pi
                * (original.masses[0, :, :2] @ (1 / population.density))
            ),
            weights=original.masses[0, :, :2].sum(1),
        ),
        rel=3e-6,
        abs=0,
    )


def test_bad_fit_inputs():
    """Reject invalid weights, hard windows, free slots and registries."""
    source = _make_mixture_fixture()
    with pytest.raises(ValueError, match="feasible"):
        _fit_test_population(source, windows=[1.0], capacity=3)
    source.population[0, 2] = 0.5
    with pytest.raises(ValueError, match="equal source weights"):
        _fit_test_population(source, capacity=3)
    with pytest.raises(ValueError, match="unique"):
        StatisticalParticleData.from_resolved(
            _make_singleton_fixture(), water_index=2, species=("x", "x")
        )
    source = _make_singleton_fixture()
    source.masses[1, 0, 0] = 1
    with pytest.raises(ValueError):
        _fit_test_population(source)


def test_archive_restart_and_analysis(tmp_path):
    """Preserve mutable continuation and prevent resuming from an observation.

    Args:
        tmp_path: Temporary directory for checkpoint and snapshot files.
    """
    population = _fit_test_population(
        _make_singleton_fixture(), capacity=2, buffer_capacity=2
    )
    box = population.boxes[0]
    box.role[1] = 1
    box.clock = 3600.0
    box.allocation[:] = [0.4, 0.3]
    box.rng[:] = [42, 789]
    path = tmp_path / "checkpoint.npz"
    save_statistical_particles(path, population)
    restored = load_statistical_particles(path)
    original_header, original_arrays = _pack_statistical_state(population)
    restored_header, restored_arrays = _pack_statistical_state(restored)
    assert restored_header == original_header
    assert restored_arrays.keys() == original_arrays.keys()
    for key in original_arrays:
        np.testing.assert_array_equal(
            original_arrays[key], restored_arrays[key]
        )
    np.testing.assert_array_equal(
        restored.materialize(0, seed=18).masses,
        population.materialize(0, seed=18).masses,
    )
    restored.boxes[0].rng[1] += 1
    assert box.rng[1] == 789
    save_statistical_particles(path, population, checkpoint=False)
    with pytest.raises(ValueError, match="checkpoint"):
        load_statistical_particles(path)
    np.testing.assert_array_equal(
        load_statistical_particles(path, checkpoint=False).number_density,
        population.number_density,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_warp_transfer_empty_and_nonempty(device):
    """Round-trip typed arrays, empty slots and independent storage.

    Args:
        device: Warp CPU or CUDA device selected by parametrization.
    """
    import warp as wp
    from particula.gpu.statistical_particles import (
        from_warp_statistical_particles,
        to_warp_statistical_particles,
    )

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("requires physical CUDA")
    population = _fit_test_population(
        _make_singleton_fixture(), capacity=2, buffer_capacity=1
    )
    owned = to_warp_statistical_particles(population, device=device)
    restored = from_warp_statistical_particles(owned)
    assert owned.device == device
    for field_name, original_array in _pack_statistical_state(population)[
        1
    ].items():
        np.testing.assert_array_equal(
            original_array, _pack_statistical_state(restored)[1][field_name]
        )
    restored.volume[0] = 19
    assert population.volume[0] == 0.5


def test_single_material_and_symmetric_triangle_integrals():
    """Integrate a symmetric triangular PDF with an independent exact moment."""
    from particula.particles._statistical.integrals import (
        _get_truncated_triangle_moments,
    )

    # X has endpoints 0.5, 1.5 and mode 1. Lower half has probability
    # 1/2 and conditional mean (0.5+1+1)/3. The full distribution has mean 1.
    probability, moment = _get_truncated_triangle_moments(
        np.array([0.5, 1.0, 1.5]),
        np.array([0.5]),
        np.array([0.5]),
        np.array([1.0]),
    )
    np.testing.assert_allclose(probability, [0, 0.5, 1], atol=1e-15)
    np.testing.assert_allclose(moment, [0, 5 / 12, 1], atol=1e-15)
    source = ParticleData(
        masses=np.linspace(1e-18, 1.02e-18, 20)[None, :, None],
        population=np.ones((1, 20)),
        density=np.array([1500.0]),
        charge=np.zeros((1, 20)),
        volume=np.array([0.1]),
        distribution_type="particle_resolved",
    )
    population = StatisticalParticleData.from_resolved(
        source, species=["dry"], capacity=3, windows=[1.1], attempts=2
    )
    np.testing.assert_allclose(
        population.materialize(0, seed=101).species_mass_inventory[:, :1],
        source.species_mass_inventory,
        rtol=2e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        population.get_distributions(0, [0, 1], [0, 0.5, 1])[
            "species_by_fraction"
        ],
        [[0.0, 0.0, source.masses.sum()]],
        rtol=2e-13,
        atol=0,
    )


def test_continuation_sequence_and_corrupt_packet(tmp_path):
    """Continuations resume at the next draw with buffered population included.

    Args:
        tmp_path: Temporary directory for the restart and failed-save check.
    """
    population = _fit_test_population(
        _make_singleton_fixture(), capacity=2, buffer_capacity=1
    )
    population.boxes[0].role[1] = 3
    population.boxes[0].row_ids[1] = 157
    population.box_ids = (200, 915)
    first = population.next_physics_seed(0)
    path = tmp_path / "state.npz"
    save_statistical_particles(path, population)
    expected = [population.next_physics_seed(0) for _ in range(4)]
    assert first not in expected
    resumed = load_statistical_particles(path)
    resumed.materialize(0, seed=123)
    assert [resumed.next_physics_seed(0) for _ in range(4)] == expected
    np.testing.assert_array_equal(resumed.boxes[0].row_ids, [0, 157])
    resumed.boxes[0].packet["mode"][0] = 1.1
    with pytest.raises(ValueError, match="triangle"):
        save_statistical_particles(path, resumed)
    np.testing.assert_array_equal(
        load_statistical_particles(path).boxes[0].rng, [0, 1]
    )


def test_independent_refit_and_absent_species():
    """Window selection is reproducible and a zero species stays absent."""
    source = _make_mixture_fixture()
    source.masses[:, :, 1] = 0.0
    source.masses[:, :, 0] = np.linspace(1.0, 1.02, source.n_particles) * 1e-18
    forward_fit = _fit_test_population(
        source, capacity=6, windows=(1.06, 1.10), attempts=2
    )
    reverse_fit = _fit_test_population(
        source, capacity=6, windows=(1.10, 1.06), attempts=2
    )
    assert forward_fit.boxes[0].window == reverse_fit.boxes[0].window
    for name in forward_fit.boxes[0].packet:
        np.testing.assert_array_equal(
            forward_fit.boxes[0].packet[name], reverse_fit.boxes[0].packet[name]
        )
    np.testing.assert_array_equal(
        forward_fit.get_distributions(0, [0, 1], [0, 0.01, 1])[
            "species_by_fraction"
        ][1],
        0,
    )


def test_builder_preserves_boxes_without_pint(monkeypatch):
    """Build from cubic metres when the optional unit registry is unavailable.

    Args:
        monkeypatch: Temporarily disable the Pint registry for this test.
    """
    from particula.particles import StatisticalParticleDataBuilder
    from particula.util import convert_units

    monkeypatch.setattr(convert_units, "unit_registry", None)

    original = _fit_test_population(
        _make_singleton_fixture(), capacity=2, buffer_capacity=1
    )
    rebuilt = (
        StatisticalParticleDataBuilder()
        .set_boxes(original.boxes)
        .set_species(original.species)
        .set_volume([0.5, 2.0])
        .set_capacity(2, 1)
        .build()
    )
    assert rebuilt.boxes[0] is original.boxes[0]
    np.testing.assert_allclose(rebuilt.number_density, original.number_density)

    with pytest.raises(ImportError, match="pint"):
        StatisticalParticleDataBuilder().set_volume(500, "liter")


def test_builder_converts_volume_from_litres():
    """Convert per-box litres to cubic metres when Pint is installed."""
    pytest.importorskip("pint")
    from particula.particles import StatisticalParticleDataBuilder

    original = _fit_test_population(_make_singleton_fixture())
    rebuilt = (
        StatisticalParticleDataBuilder()
        .set_boxes(original.boxes)
        .set_species(original.species)
        .set_volume([500.0, 2000.0], "liter")
        .build()
    )
    np.testing.assert_allclose(rebuilt.volume, [0.5, 2.0])


def test_prepared_statistical_dilution_preserves_source_and_rng():
    """Preparing and stepping a loss owner leaves its source untouched."""
    pytest.importorskip("warp")
    population = _fit_test_population(_make_singleton_fixture(), capacity=2)
    aggregate = _build_test_aerosol(population)
    before = {
        name: value.copy()
        for name, value in _pack_statistical_state(population)[1].items()
    }
    process = Dilution(DilutionStrategy(0.001))
    with process.prepare(aggregate, device="cpu", time_step=1) as owner:
        owner.step()
    for field_name, field_array in _pack_statistical_state(population)[
        1
    ].items():
        np.testing.assert_array_equal(field_array, before[field_name])


def test_source_layout_does_not_change_fit():
    """Column slicing and transposed source storage must produce the same fit."""
    source = _make_mixture_fixture()
    clone = source.copy()
    clone.masses = np.asfortranarray(source.masses)
    contiguous_fit = _fit_test_population(
        source, capacity=8, windows=(1.05**3,), attempts=2
    )
    fortran_fit = _fit_test_population(
        clone, capacity=8, windows=(1.05**3,), attempts=2
    )
    for name in contiguous_fit.boxes[0].packet:
        np.testing.assert_array_equal(
            contiguous_fit.boxes[0].packet[name],
            fortran_fit.boxes[0].packet[name],
        )
    assert (
        contiguous_fit.boxes[0].diameter_gain
        == fortran_fit.boxes[0].diameter_gain
    )
