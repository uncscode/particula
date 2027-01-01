"""Scientific and transactional checks for weighted chamber survival."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest
from particula.dynamics import (
    ChargedWallLossStrategy,
    CoupledCylindricalWallLossStrategy,
    CoupledRectangularWallLossStrategy,
    CoupledSphericalWallLossStrategy,
    CylindricalWallLossStrategy,
    Dilution,
    DilutionStrategy,
    RectangularWallLossStrategy,
    SphericalWallLossStrategy,
    WallLoss,
)
from particula.dynamics.statistical_loss import (
    _binomial_survivors,
    _inventory_tolerance,
    _rounded_material_sum,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleBox,
    StatisticalParticleData,
)
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)
from particula.particles.statistical_exchange import StatisticalExchange
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)


def _population(*, integer=False):
    """Return unequal independently charged parents and a second empty box."""
    source = _make_singleton_fixture()
    if integer:
        source.population[0, :2] = [42, 79]
    return _fit_test_population(source, capacity=2, buffer_capacity=1)


def _wall_strategies():
    """Return every native chamber geometry and both rectangular field forms."""
    common = dict(
        wall_eddy_diffusivity=0.031, distribution_type="particle_resolved"
    )
    return (
        SphericalWallLossStrategy(chamber_radius=0.4, **common),
        RectangularWallLossStrategy(
            chamber_dimensions=(0.7, 1.1, 1.8), **common
        ),
        CoupledSphericalWallLossStrategy(
            chamber_radius=0.4,
            field_axis="x",
            wall_electric_field=2e4,
            **common,
        ),
        CoupledCylindricalWallLossStrategy(
            chamber_radius=0.4,
            chamber_height=0.65,
            field_axis="y",
            wall_electric_field=-2e4,
            **common,
        ),
        CoupledRectangularWallLossStrategy(
            chamber_dimensions=(0.7, 1.1, 1.8),
            field_axis="y",
            wall_electric_field=-2e4,
            **common,
        ),
        CylindricalWallLossStrategy(
            chamber_radius=0.4, chamber_height=0.65, **common
        ),
        ChargedWallLossStrategy(
            chamber_geometry="spherical",
            chamber_radius=0.4,
            wall_electric_field=2e5,
            wall_potential=-8.0,
            **common,
        ),
        ChargedWallLossStrategy(
            chamber_geometry="rectangular",
            chamber_dimensions=(0.7, 1.1, 1.8),
            wall_electric_field=(2e5, -3e4, 5e4),
            wall_potential=-8.0,
            **common,
        ),
        ChargedWallLossStrategy(
            chamber_geometry="rectangular",
            chamber_dimensions=(0.7, 1.1, 1.8),
            wall_electric_field=-2e5,
            wall_potential=8.0,
            **common,
        ),
    )


def _inventories(aerosol):
    """Measure physical sink quantities independently of the implementation."""
    p = aerosol.particles
    return dict(
        number=p.population.sum(axis=1),
        dry_species_mass=p.species_mass_inventory,
        water_mass=p.water_mass_inventory,
        charge=p.charge_inventory,
        gas_mass=aerosol.gas.concentration * p.volume[:, None],
    )


def _assert_budget(before, after, sink):
    """Check each per-box budget including signed charge with cancellation."""
    for name in before:
        np.testing.assert_allclose(
            after[name] + sink[name],
            before[name],
            rtol=2e-13,
            atol=1e-13 if name == "charge" else 0,
            err_msg=name,
        )


def _shared_row_aerosol(receiver):
    """Transfer a trace cohort to an occupied, capacity-one receiver."""
    resolved = ParticleData(
        masses=np.array([[[1e-12]], [[3e-12]]]),
        population=np.array([[40 * np.finfo(float).tiny], [receiver]]),
        charge=np.zeros((2, 1)),
        density=np.array([1500.0]),
        volume=np.array([0.8, 1.6]),
        distribution_type="particle_resolved",
    )
    particles = StatisticalParticleData.from_resolved(
        resolved, species=("org",), capacity=1, buffer_capacity=0
    )
    StatisticalExchange(((0, 1, 0.25),)).apply(particles, 1.0)
    particles.validate_representation()
    aerosol = _build_test_aerosol(particles)
    aerosol.gas.concentration[:] = 0.02
    return aerosol


@pytest.mark.parametrize(
    "receiver,backend",
    [
        (4.0, "native"),
        (100.0, "native"),
        (1e100, "native"),
        (100.0, "cpu"),
        (100.0, "cuda:0"),
    ],
)
def test_shared_row_expected_dilution(receiver, backend):
    """Both physical endpoints survive even when their ratio underflows."""
    aerosol = _shared_row_aerosol(receiver)
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(0.001))
    if backend == "native":
        process.execute(aerosol, 1.0)
        sink = process.last_statistical_sink
    else:
        wp = pytest.importorskip("warp")
        if backend == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("physical CUDA unavailable")
        with process.prepare(aerosol, device=backend, time_step=1.0) as owner:
            owner.step()
            sink = owner.process_diagnostics()
            saved = owner.checkpoint()
        with process.resume(saved, device=backend) as resumed:
            aerosol = resumed.snapshot()

    aerosol.particles.validate_representation()
    box = aerosol.particles.boxes[1]
    if receiver == 4.0:
        np.testing.assert_array_equal(box.weight, [2.0])
    tiny = np.finfo(float).tiny
    survival = np.exp(-0.001)
    stored = box.packet["node_count"]
    active = stored[stored > 0]
    assert np.all(active >= tiny)
    np.testing.assert_allclose(
        np.sort(active * box.weight[0]),
        np.array([10 * tiny, receiver]) * survival,
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        aerosol.particles.species_mass_inventory,
        [[30 * tiny * survival * 1e-12], [receiver * survival * 3e-12]],
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        aerosol.gas.concentration, 0.02 * survival, rtol=1e-14, atol=0
    )
    _assert_budget(before, _inventories(aerosol), sink)


@pytest.mark.parametrize(
    "amount,denominator,divisor,remaining,removed",
    [
        (10, 5, 2, 3, 3),
        (4, 5, 4, 1, 2),
        (100, 50, 2, 3, 3),
        # The total fits at weight 32, but its smaller endpoint does not.
        (32, None, 2, 0, 0),
    ],
)
def test_shared_row_scale_uses_smaller_occupied_endpoint(
    amount, denominator, divisor, remaining, removed
):
    """Only the row containing the asymmetric trace flank needs rescaling."""
    tiny = np.finfo(float).tiny
    counts = np.array(
        [[amount * tiny, 2 * amount * tiny], [50.0, 50.0], [50.0, 50.0]]
    )
    # Only the trace flank carries water. At quarter survival its two
    # endpoint products are 0.2 and 0.4 of the smallest float64 kg unit.
    masses = np.zeros((3, 2, 2))
    masses[:, :, 0] = 1e-12
    if denominator is not None:
        masses[0, :, 1] = np.spacing(1.0) / denominator
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.array([0, 0, 1]),
        np.ones(3, dtype=int),
        np.arange(3),
        masses,
        counts,
        np.ones(3, dtype=int),
    )
    particles = StatisticalParticleData(
        (StatisticalParticleBox.from_packet(packet),),
        ("org",),
        np.ones(1),
        2,
        0,
    )
    aerosol = _build_test_aerosol(particles)
    unit = np.nextafter(0.0, 1.0)
    before = _inventories(aerosol)
    np.testing.assert_array_equal(
        before["water_mass"], [(remaining + removed) * unit]
    )
    process = Dilution(DilutionStrategy(np.log(divisor)))
    process.execute(aerosol, 1.0)
    particles.validate_representation()
    box = particles.boxes[0]
    np.testing.assert_array_equal(
        particles.water_mass_inventory, [remaining * unit]
    )
    sink = process.last_statistical_sink
    np.testing.assert_array_equal(sink["water_mass"], [removed * unit])
    np.testing.assert_allclose(
        particles.species_mass_inventory,
        [[200e-12 / divisor]],
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        sink["dry_species_mass"],
        [[200e-12 * (1 - 1 / divisor)]],
        rtol=1e-14,
        atol=0,
    )
    _assert_budget(before, _inventories(aerosol), sink)
    assert box.weight[1] == 64.0 / divisor
    np.testing.assert_allclose(
        box.packet["node_count"] * box.weight[[0, 0, 1], None],
        counts / divisor,
        rtol=1e-14,
        atol=0,
    )


def _exchange_two_species(donor, receiver, masses):
    """Transfer a distinct trace species into the occupied receiver row."""
    resolved = ParticleData(
        masses=np.diag(masses)[:, None, :],
        population=np.array([[donor], [receiver]]),
        charge=np.zeros((2, 1)),
        density=np.full(2, 1500.0),
        volume=np.ones(2),
        distribution_type="particle_resolved",
    )
    particles = StatisticalParticleData.from_resolved(
        resolved, species=("trace", "bulk"), capacity=1, buffer_capacity=0
    )
    StatisticalExchange(((0, 1, 0.25),)).apply(particles, 1.0)
    particles.validate_representation()
    return _build_test_aerosol(particles)


def test_shared_row_exchange_keeps_trace_species_with_normal_counts():
    """Both counts fit at the preferred weight but the dry trace vanishes."""
    aerosol = _exchange_two_species(4e-285, 1e20, [1e-20, 1e-12])
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(0.001))
    process.execute(aerosol, 1.0)
    aerosol.particles.validate_representation()
    box = aerosol.particles.boxes[1]
    expected = np.array([1e-305, 1e8]) * np.exp(-0.001)
    np.testing.assert_allclose(
        aerosol.particles.species_mass_inventory[1],
        expected,
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        np.sort(box.packet["target"]),
        np.cbrt(6 * np.array([1e-20, 1e-12]) / (np.pi * 1500.0)),
        rtol=2e-11,
        atol=0,
    )
    _assert_budget(before, _inventories(aerosol), process.last_statistical_sink)


def test_shared_row_exchange_rejects_conflicting_trace_and_moment():
    """The moment needs weight eight but the trace has 449910 mass units."""
    aerosol = _exchange_two_species(
        400 * np.finfo(float).tiny, 1e302, [1e-12, 1e6]
    )
    boxes = aerosol.particles.boxes
    aerosol.gas.concentration[:] = 0.02
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(0.001))
    with pytest.raises(ValueError, match="inventory"):
        process.execute(aerosol, 1.0)
    assert aerosol.particles.boxes is boxes
    assert process.last_statistical_sink is None
    for name, value in _inventories(aerosol).items():
        np.testing.assert_array_equal(value, before[name])


def _shared_flanks(
    counts, masses, weight, *, edges=None, rows=None, density=1500.0
):
    """Build weighted flanks with optional subgroup and row assignments."""
    species = masses.shape[2] - 1
    if edges is None:
        edges = np.arange(len(counts))
    groups = np.unique(edges)
    if rows is None:
        rows = np.zeros_like(groups)
    capacity = int(rows[-1]) + 1
    packet = _get_shape_packet(
        np.arange(7, 7 + species),
        np.full(species, density),
        rows,
        (groups == 0).astype(int),
        edges,
        masses,
        counts / weight,
        np.ones_like(edges),
        controller=True,
    )
    particles = StatisticalParticleData(
        (
            StatisticalParticleBox.from_packet(
                packet, weight=[weight] * capacity
            ),
        ),
        tuple(f"dry{i}" for i in range(species)),
        np.ones(1),
        capacity,
        0,
    )
    return _build_test_aerosol(particles)


def _two_row_limit(material):
    """Build two individually finite rows near the box overflow midpoint."""
    weight = float.fromhex("0x1.f246d46d6b38bp+0")
    members = float.fromhex("0x1.fce76a6c81f51p+511")
    mass = float.fromhex("0x1.018eb3fca40f2p+511")
    counts = np.array([[0.0, members]] * 2)
    masses = np.zeros((2, 2, 3 if material == "separate" else 2))
    masses[:, 1, 0] = mass
    if material == "separate":
        masses[1, 1, :2] = [0, mass]
    elif material == "water":
        masses[:, 1] = [1e-12, mass]
    return _shared_flanks(
        counts,
        masses,
        weight,
        rows=np.arange(2),
        density=1500.0 if material == "water" else 1e160,
    )


def _large_moment_aerosol(trace, weight, water=0.0):
    """Use separate species so the bulk dry inventory cannot hide the trace."""
    counts = np.array([[0.0, 2 * trace], [0.0, 3 * 2.0**1007]])
    masses = np.zeros((2, 2, 3))
    masses[0, 1] = [0.0, 1024.0, water]
    masses[1, 1, 0] = 32768.0
    return _shared_flanks(counts, masses, weight)


@pytest.mark.parametrize("water", [(1.375, 0.25), (0.75, 1.25)])
def test_shared_row_combined_water_with_large_moment(water):
    """A weight of two preserves the row sum despite endpoint rounding."""
    counts = np.array([[5 * 2.0**-18] * 2, [0.0, 1.875 * 2.0**1007]])
    masses = np.zeros((2, 2, 3))
    masses[0, :, 1] = 1024.0
    masses[0, :, 2] = np.array(water) * 2.0**-1058
    masses[1, 1, 0] = 32768.0
    aerosol = _shared_flanks(counts, masses, 2.0)
    process = Dilution(DilutionStrategy(np.log(1.25)))
    process.execute(aerosol, 1.0)
    particles = aerosol.particles
    particles.validate_representation()
    box = particles.boxes[0]
    survival = np.exp(-np.log(1.25))
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0], counts * survival
    )
    np.testing.assert_array_equal(
        particles.water_mass_inventory, [2 * np.nextafter(0.0, 1.0)]
    )
    np.testing.assert_array_equal(
        particles.species_mass_inventory,
        [[1.875 * 2.0**1022 * survival, 10 * 2.0**-8 * survival]],
    )
    np.testing.assert_allclose(
        box.packet["target"],
        np.cbrt(6 * np.array([1024.0, 32768.0]) / (np.pi * 1500.0)),
        rtol=1e-14,
        atol=0,
    )


def test_shared_row_subunit_trace_water():
    """Three fractional contributions sum to one surviving unit of water."""
    unit = np.nextafter(0.0, 1.0)
    counts = np.array([[0.0, 0.22]] * 3 + [[0.0, 0.6]])
    masses = np.zeros((4, 2, 2))
    masses[:, 1, 0] = 1e-12
    masses[:3, 1, 1] = unit
    aerosol = _shared_flanks(counts, masses, 0.125)
    process = Dilution(DilutionStrategy(0.01))
    before = _inventories(aerosol)
    process.execute(aerosol, 1.0)
    np.testing.assert_array_equal(
        aerosol.particles.water_mass_inventory, [unit]
    )
    np.testing.assert_array_equal(
        process.last_statistical_sink["water_mass"], [0.0]
    )
    _assert_budget(before, _inventories(aerosol), process.last_statistical_sink)


def test_shared_row_fractional_sink_reduction():
    """Check many distinct removal ratios and both sides of an exact tie."""
    unit = Fraction(np.nextafter(0.0, 1.0))
    terms = [unit / n for n in range(1, 1025)]
    assert _rounded_material_sum(terms) == float(sum(terms))
    # The last contribution changes the tie by less than the precision
    # of the first pass. The exact fallback must round to even at 1.5.
    for direction, units in [(-1, 1), (0, 2), (1, 2)]:
        terms = [unit / 3, unit / 6, unit + Fraction(direction, 2**1200)]
        assert _rounded_material_sum(terms) == float(units * unit)


loss_backends = pytest.mark.parametrize(
    "backend,mode",
    [
        ("native", "optimized"),
        ("cpu", "optimized"),
        ("cpu", "reference"),
        ("cuda:0", "optimized"),
        ("cuda:0", "reference"),
    ],
)


def _run_loss_step(aerosol, process, backend):
    """Collect a native state and the accepted ledger from either caller."""
    if backend == "native":
        process.execute(aerosol, 1.0)
        sink = process.last_statistical_sink
    else:
        wp = pytest.importorskip("warp")
        if backend == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("physical CUDA unavailable")
        with process.prepare(aerosol, device=backend, time_step=1.0) as owner:
            owner.step()
            sink = owner.process_diagnostics()
            aerosol = owner.snapshot()
    return aerosol, sink


@loss_backends
@pytest.mark.parametrize("material", ["water", "dry"])
def test_shared_row_two_rows_at_float64_limit(material, backend, mode):
    """A slightly larger loss leaves the largest finite box inventory."""
    aerosol = _two_row_limit(material)
    process = Dilution(DilutionStrategy(2e-16), algorithm_mode=mode)
    aerosol, _ = _run_loss_step(aerosol, process, backend)
    particles = aerosol.particles
    amount = (
        particles.water_mass_inventory[0]
        if material == "water"
        else particles.species_mass_inventory[0, 0]
    )
    assert amount == np.finfo(float).max


@loss_backends
def test_shared_row_distinct_dry_species_fit_box(backend, mode):
    """The combined dry mass can overflow while both species fit."""
    aerosol = _two_row_limit("separate")
    process = Dilution(DilutionStrategy(1e-16), algorithm_mode=mode)
    aerosol, _ = _run_loss_step(aerosol, process, backend)
    np.testing.assert_array_equal(
        aerosol.particles.species_mass_inventory, [[2.0**1023, 2.0**1023]]
    )


@loss_backends
def test_shared_row_trace_sink_avoids_intermediate_overflow(backend, mode):
    """Two flank products round up separately but fit when summed once."""
    maximum = np.finfo(float).max
    ulp = 2.0**971
    n = 2.0**512
    counts = np.array([[0.0, n]] * 3 + [[0.0, 1.0]])
    masses = np.zeros((4, 2, 2))
    masses[:, 1, 0] = 1e-12
    masses[:, 1, 1] = [
        (maximum - ulp) / n,
        0.51 * ulp / n,
        0.51 * ulp / n,
        np.nextafter(0.0, 1.0),
    ]
    aerosol = _shared_flanks(counts, masses, 1.0, edges=np.array([0, 1, 1, 1]))
    aerosol.particles.validate_representation()
    before = _inventories(aerosol)
    assert before["water_mass"][0] == maximum
    process = Dilution(DilutionStrategy(1600.0), algorithm_mode=mode)
    aerosol, sink = _run_loss_step(aerosol, process, backend)
    assert aerosol.particles.population.sum() == 0
    assert sink["water_mass"][0] == maximum
    _assert_budget(before, _inventories(aerosol), sink)


@loss_backends
def test_shared_row_retirement_at_float64_limit(backend, mode):
    """An upper bound can overflow while the exact sink rounds down."""
    maximum = np.finfo(float).max
    # Add a geometric sequence to the largest float. Its sum falls short
    # of the overflow midpoint by just 2**-1214 kg.
    members = [2.0**512]
    water = [maximum / members[0]]
    for exponent in range(970, -1201, -52):
        shift = exponent // 2 if exponent >= -1000 else exponent + 1022
        members.append(np.ldexp(1.0, shift))
        water.append(np.ldexp(1.0 - 2.0**-52, exponent - shift))
    counts = np.zeros((len(members), 2))
    counts[:, 1] = members
    masses = np.zeros((len(members), 2, 2))
    masses[:, 1, 0] = 1e-12
    masses[:, 1, 1] = water
    aerosol = _shared_flanks(counts, masses, 1.0)
    process = Dilution(DilutionStrategy(1600.0), algorithm_mode=mode)
    aerosol, sink = _run_loss_step(aerosol, process, backend)
    assert aerosol.particles.population.sum() == 0
    assert sink["water_mass"][0] == maximum


def test_shared_row_overflow_midpoint_rejects_exact_and_larger_sums():
    """The midpoint rounds up, even when only the upper bound overflows."""
    midpoint = Fraction(2**1024 - 2**970)
    delta = Fraction(1, 2**1214)
    assert _rounded_material_sum([midpoint - delta]) == np.finfo(float).max
    for excess in (0, delta):
        with pytest.raises(OverflowError):
            _rounded_material_sum([midpoint - delta, delta + excess])


@loss_backends
@pytest.mark.parametrize(
    "left,right,weight,depth,units",
    [
        (0.85, np.nextafter(1.5, 0.0), 1.0, 800.0, 1),
        (0.85, 1.5, 1.0, 800.0, 2),
        (0.85, np.nextafter(1.5, 2.0), 1.0, 800.0, 2),
        (0.53, 1.0, 1.5, 800.0, 2),
        (0.53, 1.0, 1.5, np.log(2.0), 1),
    ],
)
def test_shared_row_full_retirement_at_trace_midpoint(
    left, right, weight, depth, units, backend, mode
):
    """A rounded flank total must not move the trace off its midpoint."""
    unit = np.nextafter(0.0, 1.0)
    counts = np.array([[left, right]]) * weight
    masses = np.array([[[1e-12, 0.0, 0.0], [1e-12, unit, unit]]])
    aerosol = _shared_flanks(counts, masses, weight)
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(depth), algorithm_mode=mode)
    aerosol, sink = _run_loss_step(aerosol, process, backend)
    after = _inventories(aerosol)
    assert after["number"][0] == before["number"][0] * np.exp(-depth)
    assert sink["dry_species_mass"][0, 1] == units * unit
    assert sink["water_mass"][0] == units * unit
    _assert_budget(before, after, sink)


@loss_backends
@pytest.mark.parametrize(
    "pair,both", [([0.34 * 1.002, 0.66 * 1.002], False), ([0.6, 0.8], True)]
)
@pytest.mark.parametrize("water", [False, True])
def test_shared_row_single_flank_trace_species(
    pair, both, water, backend, mode
):
    """A single flank can have a normal inventory of a subnormal material."""
    unit = np.nextafter(0.0, 1.0)
    counts = np.array([pair]) * 2.0**100
    masses = np.zeros((1, 2, 3))
    masses[:, :, 0] = 1e-12
    masses[0, :, 2 if water else 1] = [unit, unit if both else 0.0]
    aerosol = _shared_flanks(counts, masses, 1.0)
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(0.001), algorithm_mode=mode)
    aerosol, sink = _run_loss_step(aerosol, process, backend)
    after = _inventories(aerosol)
    for name in ("dry_species_mass", "water_mass"):
        np.testing.assert_allclose(
            after[name],
            before[name] * np.exp(-0.001),
            rtol=1e-14,
            atol=0,
        )
        np.testing.assert_allclose(
            sink[name],
            before[name] * -np.expm1(-0.001),
            rtol=2e-13,
            atol=0,
        )
    _assert_budget(before, after, sink)


@pytest.mark.parametrize("dry", [1e-12, 1.0])
def test_shared_row_bulk_and_trace_water_use_combined_inventory(dry):
    """The smaller water contribution cannot change the rounded row total."""
    scale = 2.0**1007
    counts = np.array([[0.0, 2.0], [0.0, 3 * scale]])
    masses = np.zeros((2, 2, 2))
    masses[0, 1] = [dry, np.nextafter(0.0, 1.0)]
    masses[1, 1] = [32768.0, 1e-12]
    aerosol = _shared_flanks(counts, masses, scale / 2)
    Dilution(DilutionStrategy(np.log(2))).execute(aerosol, 1.0)
    particles = aerosol.particles
    np.testing.assert_array_equal(
        particles.water_mass_inventory, [1.5 * scale * 1e-12]
    )
    np.testing.assert_array_equal(
        particles.species_mass_inventory, [[1.5 * scale * 32768.0]]
    )
    particles.validate_representation()
    box = particles.boxes[0]
    assert np.frexp(box.weight[0])[0] == 0.5
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0], counts / 2
    )
    np.testing.assert_allclose(
        box.packet["target"],
        np.cbrt(6 * masses[:, 1, 0] / (np.pi * 1500.0)),
        rtol=1e-14,
        atol=0,
    )
    if dry == 1.0:
        np.testing.assert_array_equal(box.weight, [scale])


def test_shared_row_normal_sum_roundoff_keeps_preferred_weight():
    """Ordinary bulk addition can differ by one ulp from the exact sum."""
    counts = np.array(
        [[0.0, 10 * np.finfo(float).tiny], [0.0, 1.0], [0.0, 3.0]]
    )
    masses = np.zeros((3, 2, 2))
    masses[:, 1, 0] = [1e-12, 1e-12, 3e-12]
    aerosol = _shared_flanks(counts, masses, 1.0)
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(0.001))
    process.execute(aerosol, 1.0)
    np.testing.assert_array_equal(aerosol.particles.boxes[0].weight, [2.0])
    _assert_budget(before, _inventories(aerosol), process.last_statistical_sink)


def test_shared_row_water_just_above_rounding_midpoint():
    """The surviving trace is (0.5 + 2**-53) minimum kg units."""
    counts = np.array([[256 * np.finfo(float).tiny] * 2] * 2 + [[50.0, 50.0]])
    masses = np.zeros((3, 2, 2))
    masses[:, :, 0] = 1e-12
    masses[0, 0, 1] = 2.0**-60
    masses[1, :, 1] = 2.0**-113
    aerosol = _shared_flanks(counts, masses, 1.0)
    Dilution(DilutionStrategy(np.log(2))).execute(aerosol, 1.0)
    np.testing.assert_array_equal(
        aerosol.particles.water_mass_inventory, [np.nextafter(0.0, 1.0)]
    )


@loss_backends
@pytest.mark.parametrize("shift,trace", [(51, 2e-16), (20, 4e-7)])
def test_shared_row_water_refit_preserves_diameter(shift, trace, backend, mode):
    """The unit weight recovers water but loses dry diameter precision."""
    unit = np.finfo(float).smallest_subnormal
    survivors = np.array(
        [[0.0, np.ldexp(np.nextafter(0.5, 1.0), -shift)], [0.0, trace]]
    )
    masses = np.zeros((2, 2, 2))
    masses[:, 1, 0] = [1e-12, 3e-230]
    masses[0, 1, 1] = np.ldexp(unit, shift)
    aerosol = _shared_flanks(2 * survivors, masses, 2.0**-55)
    process = Dilution(DilutionStrategy(np.log(2)), algorithm_mode=mode)
    aerosol, sink = _run_loss_step(aerosol, process, backend)
    box = aerosol.particles.boxes[0]
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0], survivors
    )
    assert aerosol.particles.water_mass_inventory[0] == unit
    assert sink["water_mass"][0] == unit
    np.testing.assert_allclose(
        box.packet["target"],
        np.cbrt(6 * masses[:, 1, 0] / (np.pi * 1500.0)),
        rtol=1e-14,
        atol=0,
    )


@loss_backends
def test_shared_row_diameter_with_just_over_half_unit_of_water(backend, mode):
    """Keep the trace diameter and four water contributions just above half."""
    unit = np.nextafter(0.0, 1.0)
    counts = np.zeros((6, 2))
    counts[:, 1] = [12 * np.finfo(float).tiny, 100.0] + [0.25 + 2.0**-54] * 4
    masses = np.zeros((6, 2, 2))
    masses[:, 1, 0] = 1e-12
    masses[0, 1, 0] = 1.212700852283463e-12
    masses[2:, 1, 1] = unit
    aerosol = _shared_flanks(counts, masses, 2.0**-53)
    process = Dilution(DilutionStrategy(np.log(2)), algorithm_mode=mode)
    aerosol, sink = _run_loss_step(aerosol, process, backend)
    box = aerosol.particles.boxes[0]
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0], counts / 2
    )
    np.testing.assert_allclose(
        box.packet["target"],
        np.cbrt(6 * masses[:, 1, 0] / (np.pi * 1500.0)),
        rtol=1e-14,
        atol=0,
    )
    assert aerosol.particles.water_mass_inventory[0] == unit
    assert sink["water_mass"][0] == unit


def test_shared_row_subnormal_budget_uses_unrounded_relative_error():
    """One minimum unit reaches the relative budget at 5e12 units."""
    unit = np.finfo(float).smallest_subnormal
    units = np.array([0, 1, 3e12, 5e12 - 1, 5e12, 5e12 + 1])
    np.testing.assert_array_equal(
        _inventory_tolerance(units * unit, 4), [0, 0, 0, 0, unit, unit]
    )


@loss_backends
@pytest.mark.parametrize(
    "factor,depth,steps", [(1.0, 0.09656760312867523, 1), (2.0625, 0.05, 150)]
)
def test_shared_row_water_decay_through_tiny(
    factor, depth, steps, backend, mode
):
    """Compare each accepted water inventory to the exact endpoint sum."""
    counts = np.array(
        [[3.7431125463664535e-297, 4.743787890120914e-297], [50.0, 50.0]]
    )
    counts[0] *= factor
    masses = np.zeros((2, 2, 2))
    masses[:, :, 0] = 1e-12
    masses[0, :, 1] = [1.3600139180520385e-12, 1.2610379287722549e-12]
    aerosol = _shared_flanks(counts, masses, 64.0)
    if steps > 1:
        assert aerosol.particles.water_mass_inventory[0] > np.finfo(float).tiny
    process = Dilution(DilutionStrategy(depth), algorithm_mode=mode)
    for step in range(1, steps + 1):
        aerosol, _sink = _run_loss_step(aerosol, process, backend)
        box = aerosol.particles.boxes[0]
        left, right = box.packet["node_count"][0] * box.weight[0]
        np.testing.assert_allclose(
            [left, right], counts[0] * np.exp(-depth * step), rtol=2e-13, atol=0
        )
        expected = float(
            Fraction(left) * Fraction(masses[0, 0, 1])
            + Fraction(right) * Fraction(masses[0, 1, 1])
        )
        assert 0 < expected < np.finfo(float).tiny
        actual = aerosol.particles.water_mass_inventory[0]
        assert abs(actual - expected) <= np.nextafter(0.0, 1.0)
        assert abs(actual - expected) / expected <= 2e-13
    if steps > 1:
        assert expected < 5e12 * np.finfo(float).smallest_subnormal
        assert actual == expected


@loss_backends
@pytest.mark.parametrize(
    "trace,bulk,dry,weight,depth",
    [
        *(
            (n * np.finfo(float).tiny, 100.0, 1e-12, 2.0**-60, 0.001)
            for n in (10, 11, 12, 20)
        ),
        # Only the intermediate weight 2**-53 resolves a normal moment
        # without overflowing the companion count.
        (
            24 * np.finfo(float).tiny,
            1.2e308 * 2.0**-52,
            1.212700852283463e-12,
            2.0**-52,
            -np.log(0.49),
        ),
        # A smaller weight would overflow the companion flank.
        (11 * np.finfo(float).tiny, 1.1e308 * 2.0**-60, 1e-12, 2.0**-60, 0.001),
        (1e-20, 2.0, 1e-230, 2.0**-80, 0.001),
        (1.0, 1e40, 1e-230, 1.0, 0.001),
        # The source moment is normal before dilution. The same weight
        # leaves a subnormal moment after attenuation.
        *(
            (
                16 * np.finfo(float).tiny,
                100.0,
                1.212700852283463e-12,
                2.0**-52,
                -np.log(survival),
            )
            for survival in (0.55, 0.125)
        ),
    ],
)
def test_shared_row_preserves_small_dry_diameter_moment(
    trace, bulk, dry, weight, depth, backend, mode
):
    """Retain a resolved diameter even if the new stored mass is normal."""
    counts = np.array([[0.0, trace], [0.0, bulk]])
    masses = np.zeros((2, 2, 2))
    masses[:, 1, 0] = [dry, 1e-12]
    aerosol = _shared_flanks(counts, masses, weight)
    process = Dilution(DilutionStrategy(depth), algorithm_mode=mode)
    aerosol, _ = _run_loss_step(aerosol, process, backend)
    box = aerosol.particles.boxes[0]
    np.testing.assert_allclose(
        box.packet["target"],
        np.cbrt(6 * masses[:, 1, 0] / (np.pi * 1500.0)),
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0], counts * np.exp(-depth)
    )


@loss_backends
@pytest.mark.parametrize(
    "trace,bulk,dry,weight,depth",
    [
        *(
            (1000 * np.finfo(float).tiny, 100.0, 1e-12, 2.0**-50, depth)
            for depth in (4.5, 4.6, 4.8, 5.0, 5.5)
        ),
        # Rounding a nonbinary source weight down overflows the companion.
        # Rounding up to 2**-53 resolves the trace moment.
        (
            14.4 * np.finfo(float).tiny,
            1.1e308 * (1.8 * 2.0**-54),
            1e-12,
            1.8 * 2.0**-54,
            0.01,
        ),
        # The source and attenuated scales are seven powers of two apart.
        # The attenuated scale would overflow the bulk count.
        (1000 * np.finfo(float).tiny, 1.6e308 * 2.0**-50, 1e-12, 2.0**-50, 4.6),
        *((1.0, 2.0**power, 1e-230, 1.0, 0.1) for power in (50, 52, 53)),
    ],
)
def test_shared_row_diameter_across_attenuation_depths(
    trace, bulk, dry, weight, depth, backend, mode
):
    """Keep diameter and the exact physical counts used by each backend."""
    counts = np.array([[0.0, trace], [0.0, bulk]])
    masses = np.zeros((2, 2, 2))
    masses[:, 1, 0] = [dry, 1e-12]
    aerosol = _shared_flanks(counts, masses, weight)
    process = Dilution(DilutionStrategy(depth), algorithm_mode=mode)
    expected = counts * np.exp(-depth)
    if backend == "native":
        process.execute(aerosol, 1.0)
    else:
        wp = pytest.importorskip("warp")
        if backend == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("physical CUDA unavailable")
        with process.prepare(aerosol, device=backend, time_step=1.0) as owner:
            owner.step()
            resident = dict(owner.checkpoint().state)["count"][0]
            # Scalar CPU and CUDA exp can differ from NumPy by one ulp
            # before multiplication. Snapshot scaling must remain exact.
            np.testing.assert_array_max_ulp(resident, expected[:, 1], maxulp=2)
            expected[:, 1] = resident
            aerosol = owner.snapshot()
    box = aerosol.particles.boxes[0]
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0], expected
    )
    np.testing.assert_allclose(
        box.packet["target"],
        np.cbrt(6 * masses[:, 1, 0] / (np.pi * 1500.0)),
        rtol=1e-14,
        atol=0,
    )


@loss_backends
@pytest.mark.parametrize("depth", [0.8, 1.0, 2.0])
def test_shared_row_mixed_diameter_moments(depth, backend, mode):
    """Resolve both targets even when one source moment is subnormal."""
    weight = 2.0**-50
    dry = 1e-12
    diameter = np.cbrt(6 * dry / (np.pi * 1500.0))
    tiny = np.finfo(float).tiny
    unit = weight * tiny / (dry * diameter)
    counts = np.array([[0.0, 1.2 * unit], [0.0, 0.4 * unit], [0.0, 100.0]])
    masses = np.zeros((3, 2, 2))
    masses[:, 1, 0] = dry
    aerosol = _shared_flanks(counts, masses, weight)
    before = _inventories(aerosol)
    initial = aerosol.particles.boxes[0].packet
    moment = initial["node_count"][:, 1] * dry * initial["target"]
    assert 0 < moment[1] < tiny <= moment[0]
    np.testing.assert_allclose(initial["target"], diameter, rtol=1e-14, atol=0)
    process = Dilution(DilutionStrategy(depth), algorithm_mode=mode)
    aerosol, sink = _run_loss_step(aerosol, process, backend)
    box = aerosol.particles.boxes[0]
    stored = box.packet["node_count"]
    np.testing.assert_array_max_ulp(
        stored * box.weight[0], counts * np.exp(-depth), maxulp=2
    )
    assert np.all(stored[:, 1] * dry * box.packet["target"] >= tiny)
    np.testing.assert_allclose(
        box.packet["target"], diameter, rtol=1e-14, atol=0
    )
    _assert_budget(before, _inventories(aerosol), sink)


@pytest.mark.parametrize("water", [0.0, np.finfo(float).smallest_subnormal])
def test_shared_row_overflow_rejects_physical_inventory(water):
    """A finite stored mass can still overflow in physical kilograms."""
    masses = np.zeros((2, 2, 2))
    # Keep the removed mass finite to isolate the survivor conversion.
    masses[:, 1, 0] = [1e109, 1e-12]
    masses[1, 1, 1] = water
    counts = np.array([[0.0, 2e200], [0.0, 1.0]])
    aerosol = _shared_flanks(counts, masses, 2.0**665)
    boxes = aerosol.particles.boxes
    process = Dilution(DilutionStrategy(0.001))
    with pytest.raises(ValueError, match="inventory"):
        process.execute(aerosol, 1.0)
    assert aerosol.particles.boxes is boxes
    assert process.last_statistical_sink is None


def test_shared_row_normal_water_from_subnormal_products():
    """Four water products have a normal sum, with one ulp of roundoff."""
    counts = np.array([[0.0, 2.0**1023]] + [[0.0, 1.0]] * 4)
    masses = np.zeros((5, 2, 2))
    masses[:, 1, 0] = 1e-12
    masses[1:, 1, 1] = 0.3 * np.finfo(float).tiny
    aerosol = _shared_flanks(counts, masses, 1.0)
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(0.001))
    process.execute(aerosol, 1.0)
    after = _inventories(aerosol)
    np.testing.assert_array_max_ulp(
        after["water_mass"], before["water_mass"] * np.exp(-0.001), maxulp=1
    )
    _assert_budget(before, after, process.last_statistical_sink)


@pytest.mark.parametrize("fraction", [1.25, 1.0, np.nextafter(1.0, 0.0), 0.75])
def test_shared_row_survival_with_large_diameter_moment(fraction):
    """Keep both dry species and the diameter across the stored count floor."""
    scale = 2.0**1007
    trace = fraction * (scale * np.finfo(float).tiny)
    aerosol = _large_moment_aerosol(trace, scale / 2)
    particles = aerosol.particles
    process = Dilution(DilutionStrategy(np.log(2)))
    with np.errstate(over="raise", invalid="raise"):
        process.execute(aerosol, 1.0)
        particles.validate_representation()
    box = particles.boxes[0]
    if fraction >= 1:
        np.testing.assert_array_equal(box.weight, [scale])
    np.testing.assert_array_equal(
        box.packet["node_count"][:, 1] * box.weight[0], [trace, 1.5 * scale]
    )
    np.testing.assert_array_equal(
        particles.species_mass_inventory,
        [[1.5 * scale * 32768.0, trace * 1024.0]],
    )
    np.testing.assert_array_equal(
        process.last_statistical_sink["dry_species_mass"],
        particles.species_mass_inventory,
    )
    np.testing.assert_allclose(
        box.packet["target"][1],
        np.cbrt(6 * 32768.0 / (np.pi * 1500.0)),
        rtol=1e-14,
        atol=0,
    )


def test_shared_row_moment_preserves_trace_water():
    """Only weight two keeps both the moment and two mass units of water."""
    aerosol = _large_moment_aerosol(2.0**-16, 4.0, water=2.0**-1057)
    process = Dilution(DilutionStrategy(np.log(2)))
    process.execute(aerosol, 1.0)
    np.testing.assert_array_equal(aerosol.particles.boxes[0].weight, [2.0])
    np.testing.assert_array_equal(
        aerosol.particles.water_mass_inventory, [2 * np.nextafter(0.0, 1.0)]
    )


@pytest.mark.parametrize(
    "trace,weight,water,error",
    [
        (1.5 * np.finfo(float).tiny, 3.0, 0.0, "moment"),
        (3 * 2.0**-17, 6.0, 2.0**-1057, "inventory"),
    ],
)
def test_shared_row_moment_rejects_incompatible_binary_scales(
    trace, weight, water, error
):
    """Weight two would lose the count floor or an odd unit of water mass."""
    aerosol = _large_moment_aerosol(trace, weight, water)
    aerosol.gas.concentration[:] = 0.02
    boxes = aerosol.particles.boxes
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(np.log(2)))
    with pytest.raises(ValueError, match=error):
        process.execute(aerosol, 1.0)
    assert aerosol.particles.boxes is boxes
    assert process.last_statistical_sink is None
    for name, value in _inventories(aerosol).items():
        np.testing.assert_array_equal(value, before[name])


def test_shared_row_below_physical_floor_rejects_entire_substep():
    """The donor could advance, but the receiver would retain 0.625 tiny."""
    aerosol = _shared_row_aerosol(100.0)
    boxes = aerosol.particles.boxes
    before = _inventories(aerosol)
    process = Dilution(DilutionStrategy(np.log(16)))
    with pytest.raises(ValueError, match="MIN_POSITIVE_COUNT"):
        process.execute(aerosol, 1.0)
    assert aerosol.particles.boxes is boxes
    assert process.last_statistical_sink is None
    for name, value in _inventories(aerosol).items():
        np.testing.assert_array_equal(value, before[name])


def test_dilution_exact_gas_particle_and_restart_shape():
    """Compare multi-step dilution with its analytic exponential decay."""
    aerosol = _build_test_aerosol(_population())
    aerosol.gas.concentration[:] = [[3e-7], [7e-5]]
    before = _inventories(aerosol)
    seeds = [box.rng.copy() for box in aerosol.particles.boxes]
    process = Dilution(DilutionStrategy(0.02))
    np.testing.assert_allclose(
        process.rate(aerosol),
        -0.02 * before["number"] / aerosol.particles.volume,
    )
    process.execute(aerosol, 25.0, sub_steps=5)
    after = _inventories(aerosol)
    for name in after:
        np.testing.assert_allclose(
            after[name],
            before[name] * np.exp(-0.5),
            rtol=1e-13,
            atol=1e-15 if name == "charge" else 0,
        )
    _assert_budget(before, after, process.last_statistical_sink)
    for box, seed in zip(aerosol.particles.boxes, seeds, strict=True):
        assert box.clock == 25.0
        np.testing.assert_array_equal(box.rng, seed)
    process.execute(aerosol, 0.0)
    assert all(not v.any() for v in process.last_statistical_sink.values())
    process.execute(aerosol, 100000.0)
    assert all(len(box.weight) == 0 for box in aerosol.particles.boxes)
    assert not aerosol.gas.concentration.any()


@pytest.mark.parametrize("strategy", _wall_strategies())
def test_statistical_walls_against_resolved_member_coefficients(strategy):
    """Resolve wet matter and signed charge consistently for every geometry."""
    aerosol = _build_test_aerosol(_population())
    aerosol.gas.concentration[:] = 2e-7
    source = _make_singleton_fixture()
    resolved = ParticleData(
        masses=source.masses[:1],
        population=source.population[:1],
        charge=source.charge[:1],
        density=source.density,
        volume=source.volume[:1],
        distribution_type="particle_resolved",
    )
    coefficients = strategy.loss_coefficient(resolved, 290.0, 1e5)[:2]
    before = _inventories(aerosol)
    process = WallLoss(strategy)
    expected = source.population[0, :2] * np.exp(-400.0 * coefficients)
    np.testing.assert_allclose(
        process.rate(aerosol)[0],
        -(source.population[0, :2] @ coefficients) / source.volume[0],
    )
    process.execute(aerosol, 400.0, sub_steps=2)
    np.testing.assert_allclose(
        aerosol.particles.population[0, :2], expected, rtol=1e-13
    )
    assert np.all(process.last_statistical_sink["gas_mass"] == 0)
    _assert_budget(before, _inventories(aerosol), process.last_statistical_sink)


def test_binomial_mean_and_variance_and_counter():
    """Verify physical-member variance over independent seeded ensembles."""
    size, population, survival = 3072, 30, 0.41
    samples = []
    for seed in range(size):
        key = np.random.SeedSequence(seed).generate_state(1, dtype=np.uint64)[0]
        count, cursor = _binomial_survivors(
            population, -np.log(survival), int(key), 19
        )
        assert cursor == 19 + population
        samples.append(count)
    expected = population * survival * (1 - survival)
    assert abs(np.mean(samples) - population * survival) < 5 * np.sqrt(
        expected / size
    )
    assert abs(np.var(samples, ddof=1) - expected) < 5 * expected * np.sqrt(
        2 / (size - 1)
    )
    assert _binomial_survivors(30, 0.0, 0, 19) == (30.0, 19)
    assert _binomial_survivors(30, 2000.0, 0, 19) == (0.0, 19)


def test_fractional_binomial_rejection_rolls_back_all_boxes_and_gas():
    """A bad second parcel cannot publish early gas, particle or RNG updates."""
    population = _population(integer=True)
    population.boxes = (population.boxes[0], deepcopy(population.boxes[0]))
    population.boxes[1].weight[0] = 0.125
    aerosol = _build_test_aerosol(population)
    aerosol.gas.concentration[:] = 1e-6
    before = _inventories(aerosol)
    original = population.boxes
    process = Dilution(DilutionStrategy(0.04), statistical_survival="binomial")
    with pytest.raises(ValueError, match="integral"):
        process.execute(aerosol, 10.0)
    for name, value in _inventories(aerosol).items():
        np.testing.assert_array_equal(value, before[name])
    assert population.boxes is original
    assert process.last_statistical_sink is None


def test_integral_survival_stays_integral_after_repeated_refits():
    """An integer physical count remains eligible for the next native draw."""
    aerosol = _build_test_aerosol(_population(integer=True))
    process = Dilution(DilutionStrategy(0.01), statistical_survival="binomial")
    for _ in range(100):
        process.execute(aerosol, 1)
        counts = aerosol.particles.population
        np.testing.assert_array_equal(counts, np.floor(counts))
    assert counts.sum() < 80


@pytest.mark.parametrize("count,depth", [(1e100, 750), (1e100, 740), (1, 706)])
def test_tiny_representable_survivors_retain_their_flank(count, depth):
    """Retain the shape when absolute survival fits but its fraction underflows."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    fit = _one_flank()
    fit.boxes[0].weight[:] = count
    aerosol = _build_test_aerosol(fit)
    aerosol.gas.concentration[:] = count
    process = Dilution(DilutionStrategy(1.0))
    process.execute(aerosol, depth)
    expected = float(np.longdouble(count) * np.exp(-np.longdouble(depth)))
    assert expected > 0
    np.testing.assert_allclose(
        fit.population.sum(), expected, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        aerosol.gas.concentration, expected, rtol=1e-13, atol=0
    )
    assert fit.boxes[0].row_ids.tolist() == [71]


def test_binomial_cost_limit_is_atomic():
    """Reject huge central binomials without starting a prohibitively long draw."""
    population = _population(integer=True)
    population.boxes[0].weight[0] = 2**40
    aerosol = _build_test_aerosol(population)
    aerosol.gas.concentration[:] = 1
    before = population.boxes
    process = Dilution(DilutionStrategy(1.0), statistical_survival="binomial")
    with pytest.raises(ValueError, match="work limit"):
        process.execute(aerosol, 0.7)
    assert before is population.boxes
    np.testing.assert_array_equal(aerosol.gas.concentration, 1)


@pytest.mark.parametrize("depth", [708.0, 744.0, 745.0])
def test_expected_loss_rejects_subnormal_particles_before_mutation(depth):
    """A positive unrepresentable endpoint aborts the particle and gas step."""
    from particula.particles.tests.statistical_condensation_shape_test import (
        _one_flank,
    )

    aerosol = _build_test_aerosol(_one_flank())
    aerosol.gas.concentration[:] = 1
    before = aerosol.particles.boxes
    process = Dilution(DilutionStrategy(1.0))
    with pytest.raises(ValueError, match="MIN_POSITIVE_COUNT"):
        process.execute(aerosol, depth)
    assert aerosol.particles.boxes is before
    assert process.last_statistical_sink is None
    np.testing.assert_array_equal(aerosol.gas.concentration, 1)


@pytest.mark.parametrize("process", ["emission", "dilution"])
@pytest.mark.parametrize("backend", ["native", "cpu", "cuda:0"])
def test_fitted_chemistry_spectrum_survives_source_and_uniform_loss(
    process, backend
):
    """Adding pure water or applying uniform loss preserves the dry chemistry CDF."""
    from particula.dynamics.nucleation.statistical_source import (
        emit_statistical_particles,
    )
    from particula.particles.tests.statistical_shape_compression_test import (
        _make_multispecies_plume,
    )

    _, particles = _make_multispecies_plume(n_members=600, capacity=24)
    particles.buffer_capacity = 1
    diameter = np.array([1e-6])
    fraction = np.linspace(0, 1, 101)
    before = particles.get_distributions(0, diameter, fraction)[
        "species_by_fraction"
    ]
    water_source = [0, 0, 0, 1e-18]
    dilution = Dilution(DilutionStrategy(0.25))
    if backend == "native":
        if process == "emission":
            emit_statistical_particles(particles, 4, water_source)
        else:
            dilution.execute(_build_test_aerosol(particles), 1.0)
    else:
        wp = pytest.importorskip("warp")
        if backend == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("physical CUDA unavailable")
        from particula.gpu.statistical_loss import WarpStatisticalLoss
        from particula.gpu.statistical_source import WarpStatisticalSource

        if process == "emission":
            source = WarpStatisticalSource(particles, device=backend)
            source.emit(4, water_source)
            particles = source.to_cpu()
        else:
            loss = WarpStatisticalLoss(particles, device=backend)
            gas = wp.array(np.zeros((1, 1)), device=backend)
            loss.step(dilution, 290, 1e5, 1, gas_concentration=gas)
            particles = loss.to_cpu()
    expected = before if process == "emission" else before * np.exp(-0.25)
    observed = particles.get_distributions(0, diameter, fraction)[
        "species_by_fraction"
    ]
    np.testing.assert_allclose(observed, expected, rtol=5e-12, atol=1e-28)


def test_coupled_fixed_size_survival_and_deposited_inventories():
    """Check net charge deposition for opposite charges at fixed wet size."""
    source = _make_singleton_fixture()
    source.masses[0, :2] = np.array([1.0, 2.0, 0.5]) * 1e-18
    source.population[0, :2] = [600.0, 400.0]
    source.charge[0, :2] = [-1.0, 1.0]
    aerosol = _build_test_aerosol(
        _fit_test_population(source, capacity=2, buffer_capacity=1)
    )
    strategy = CoupledRectangularWallLossStrategy(
        0.05,
        (0.8, 1.2, 1.1),
        field_axis="x",
        wall_electric_field=5000.0,
        distribution_type="particle_resolved",
    )
    coefficient = strategy.compute_coefficient_from_arrays(
        source.radii[0, :2],
        source.effective_density[0, :2],
        source.charge[0, :2],
        290.0,
        1e5,
    )
    np.testing.assert_array_equal(coefficient[0], coefficient[1])
    survival = np.exp(-coefficient[0] * 3600)
    assert 0.1 < survival < 0.9
    process = WallLoss(strategy)
    before = _inventories(aerosol)
    process.execute(aerosol, 3600, sub_steps=4)
    sink = process.last_statistical_sink
    after = _inventories(aerosol)
    _assert_budget(before, after, sink)
    assert sink["charge"][0] < 0
    for name in ("number", "dry_species_mass", "water_mass", "charge"):
        np.testing.assert_allclose(
            after[name], before[name] * survival, rtol=2e-13
        )
        np.testing.assert_allclose(
            sink[name], before[name] * (1 - survival), rtol=2e-13
        )
