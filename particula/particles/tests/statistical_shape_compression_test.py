"""Tests for F01 shape-node compression, bounded projection and ROS3 budget."""

from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol
from particula.dynamics import (
    BrownianCoagulationStrategy,
    Coagulation,
    CondensationIsothermal,
    Dilution,
    DilutionStrategy,
    MassCondensation,
)
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
)
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.dynamics.condensation.statistical_condensation import (
    StatisticalCondensationLayout,
)
from particula.dynamics.multivapor_parcel import ParcelVapor
from particula.dynamics.nucleation.statistical_source import (
    emit_statistical_particles,
)
from particula.dynamics.statistical_parcel import (
    StatisticalParcelHandoff,
    _bind_parcel_layout,
)
from particula.execution.statistical_endpoints import build_endpoints
from particula.gas import (
    ConstantVaporPressureStrategy,
    EnvironmentData,
    GasData,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleBox,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical.condensation_shape import (
    _close_subgroup_counts,
    _get_condensation_shape,
    _get_draw_repeats,
    _get_shape_packet,
    _refine_flanks,
    _validate_shape,
    compress_shape_packet,
)
from particula.particles.activity_strategies import (
    ActivityIdealMass,
    ActivityIdealMolar,
)
from particula.particles.statistical_exchange import StatisticalExchange
from particula.particles.statistical_transport import _close_floor_counts
from particula.particles.surface_strategies import SurfaceStrategyVolume
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)


def _make_multispecies_plume(*, n_members=2000, capacity=64, seed=19):
    """Build a correlated multi-species dry+water resolved plume and fit."""
    rng = np.random.default_rng(seed)
    diam = rng.lognormal(np.log(120e-9), 0.22, n_members)
    vol = (np.pi / 6.0) * diam**3
    f_org = rng.beta(4.0, 2.5, n_members)
    f_rem = 1.0 - f_org
    f_so4 = f_rem * rng.beta(3.0, 2.0, n_members)
    f_bc = np.maximum(0.0, f_rem - f_so4)
    dens = np.array([1400.0, 1770.0, 1800.0, 1000.0])
    dry_tot = vol * (f_org * 1400.0 + f_so4 * 1770.0 + f_bc * 1800.0)
    masses = np.column_stack(
        [
            dry_tot * f_org,
            dry_tot * f_so4,
            dry_tot * f_bc,
            dry_tot * (0.1 + 0.3 * f_so4),
        ]
    )
    resolved = ParticleData(
        masses=masses[None],
        population=np.full((1, n_members), 1e4),
        charge=rng.integers(-1, 2, size=(1, n_members)).astype(float),
        density=dens,
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("organic", "sulfate", "bc"),
        water_index=3,
        capacity=capacity,
        attempts=2,
    )
    return resolved, fit


@pytest.mark.parametrize("weight", [2.0, np.nextafter(2.0, 0.0)])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("intervals", [None, 2, 3])
def test_subgroup_count_after_growth(weight, detach, intervals):
    """A mass-only change preserves each fitted count, even just below six."""
    _, fit = _make_multispecies_plume(n_members=48, capacity=16, seed=101)
    source = fit.boxes[0]
    source.weight[:] = weight
    # Each (source row ID, charge) identifies one set of whole fitted slots.
    # Transport may reorder both the rows and their subgroups.
    packet = source.packet
    expected = sorted(
        zip(
            source.row_ids[packet["row"]],
            packet["charge"],
            packet["count"] * weight,
            strict=True,
        )
    )
    assert any(n == 3 * weight for _, _, n in expected)

    def grow(particles, quadrature, resolution=1):
        """Force writeback without evaporation or a gas solver."""
        layout, nodes = StatisticalCondensationLayout.from_particles(
            particles, quadrature=quadrature, flank_intervals=resolution
        )
        nodes.masses *= 1.01
        return layout.restore(nodes, elapsed=1.0)

    particles = fit
    if detach:
        transport = StatisticalParticleTransport.from_populations(fit)
        particles = transport.to_statistical_particles(0)
    if intervals is not None:
        particles = grow(particles, "flank", intervals)
    result = grow(particles, "subgroup")
    box = result.boxes[0]
    packet = box.packet
    np.testing.assert_array_equal(
        packet["edge_group"], np.arange(len(expected))
    )
    actual = sorted(
        zip(
            box.row_ids[packet["row"]],
            packet["charge"],
            packet["node_count"][:, 1] * box.weight[packet["row"]],
            strict=True,
        )
    )
    assert actual == expected
    factor = 1.01 if intervals is None else 1.01**2
    np.testing.assert_allclose(
        result.species_mass_inventory,
        fit.species_mass_inventory * factor,
        rtol=1e-13,
        atol=0,
    )
    np.testing.assert_allclose(
        result.water_mass_inventory,
        fit.water_mass_inventory * factor,
        rtol=1e-13,
        atol=0,
    )
    air = Aerosol(
        particles=result,
        gas=GasData(
            ["A"], np.array([0.15]), np.array([[2e-6]]), np.array([True])
        ),
        environment=EnvironmentData([298.15], [101325.0], [[1.2]]),
    )
    loss = Dilution(DilutionStrategy(0.05), statistical_survival="binomial")
    if weight == 2.0:
        loss.execute(air, 1.0)
    else:
        before = box.rng.copy()
        with pytest.raises(ValueError, match="integral cohort"):
            loss.execute(air, 1.0)
        np.testing.assert_array_equal(box.rng, before)


@pytest.mark.parametrize("fraction", [0.25, 0.5])
@pytest.mark.parametrize("weight", [2.0, np.nextafter(2.0, 0)])
def test_reunited_subgroups_keep_their_original_counts(fraction, weight):
    """A second transport session must close the two fragments together."""
    rng = np.random.default_rng(101)
    volume = np.pi / 6 * rng.lognormal(np.log(110e-9), 0.18, 48) ** 3
    organic = rng.beta(4.0, 2.5, 48)
    dry = volume * (organic * 1400 + (1 - organic) * 1770)
    masses = np.zeros((2, 48, 3))
    masses[0] = np.column_stack((dry * organic, dry * (1 - organic), dry * 0.2))
    resolved = ParticleData(
        masses=masses,
        population=np.repeat([[weight], [0.0]], 48, axis=1),
        charge=np.vstack((rng.integers(-1, 2, 48), np.zeros(48))),
        density=np.array([1400.0, 1770.0, 1000.0]),
        volume=np.full(2, 0.8),
        distribution_type="particle_resolved",
    )
    initial = StatisticalParticleData.from_resolved(
        resolved,
        species=("org", "so4"),
        water_index=2,
        capacity=16,
        buffer_capacity=8,
        attempts=1,
    )

    def move(data, donor, share):
        """Detach both parcels before the next transfer."""
        pair = StatisticalParticleTransport.from_populations(
            data, data, boxes=(0, 1)
        )
        pair.exchange(donor, share)
        boxes = tuple(pair.to_statistical_particles(i).boxes[0] for i in (0, 1))
        return replace(data, boxes=boxes)

    reunited = move(move(initial, 0, fraction), 1, 1.0)
    layout, nodes = StatisticalCondensationLayout.from_particles(
        reunited, quadrature="subgroup"
    )
    nodes.masses *= 1.01
    projected = layout.restore(nodes, elapsed=1.0)
    source = initial.boxes[0].packet
    for data in (reunited, projected):
        box = data.boxes[0]
        packet = box.packet
        origins = packet["exchange_origin"]
        np.testing.assert_array_equal(np.sort(origins), np.arange(35))
        np.testing.assert_array_equal(
            packet["charge"], source["charge"][origins]
        )
        np.testing.assert_array_equal(
            packet["count"] * box.weight[packet["row"]],
            source["count"][origins] * weight,
        )


def _floor_box(weight, ratio=1, *, second_species=False):
    """Return a flank whose smaller physical endpoint weight equals tiny."""
    tiny = np.finfo(float).tiny
    endpoint = (
        np.nextafter(2 * tiny, 0) / weight / 2
        if weight == 0.559
        else tiny / weight
    )
    assert endpoint * weight == tiny
    mass = np.array([[[1.0, 0.2], [4.0, 0.4]]])
    if second_species:
        mass = np.insert(mass, 1, 0.0, axis=2)
    packet = _get_shape_packet(
        registry=np.array([7, 8] if second_species else [7]),
        density=np.full(mass.shape[2] - 1, 1500.0),
        row=np.array([0]),
        charge=np.array([2]),
        group=np.array([0]),
        mass=mass,
        count=np.array([[endpoint, ratio * endpoint]]),
        draws=np.array([12]),
        exchange_origin=np.array([93]),
    )
    return StatisticalParticleBox.from_packet(packet, weight=[weight])


@pytest.mark.parametrize("weight, ratio", [(0.559, 1), (0.7, 2), (1.0, 1)])
def test_detachment_preserves_normal_endpoints_at_the_floor(weight, ratio):
    """Scaling the sum can round below the sum of the scaled endpoints."""
    tiny = np.finfo(float).tiny
    total = (1 + ratio) * tiny
    if weight < 1:
        total = np.nextafter(total, 0)
    box = _floor_box(weight, ratio)
    source = StatisticalParticleData((box,), ("organic",), np.ones(1), 4, 2)
    transport = StatisticalParticleTransport.from_populations(source)
    result = transport.to_statistical_particles(0)
    result.validate_representation()
    detached = result.boxes[0]
    np.testing.assert_array_equal(
        detached.packet["node_count"] * detached.weight[0],
        [[tiny, ratio * tiny]],
    )
    assert result.population[0, 0] == total
    np.testing.assert_array_equal(detached.packet["exchange_origin"], [93])
    np.testing.assert_array_equal(
        detached.packet["node_mass"], box.packet["node_mass"]
    )
    for field in (
        "species_mass_inventory",
        "water_mass_inventory",
        "charge_inventory",
    ):
        np.testing.assert_array_equal(
            getattr(result, field), getattr(source, field)
        )


def _detach_floor_with_peer(origin, counts, weight):
    """Transfer a second flank into the only available receiver row."""
    peer = _get_shape_packet(
        registry=np.array([7]),
        density=np.array([1500.0]),
        row=np.array([0]),
        charge=np.array([2]),
        group=np.array([0]),
        mass=np.array([[[2.0, 0.2] if counts[0] else [0.0, 0.0], [3.0, 0.4]]]),
        count=np.array([counts]),
        draws=np.array([1]),
        exchange_origin=np.array([origin]),
    )
    boxes = (
        _floor_box(0.559),
        StatisticalParticleBox.from_packet(peer, weight=[weight]),
    )
    data = StatisticalParticleData(boxes, ("organic",), np.ones(2), 1, 0)
    pair = StatisticalParticleTransport.from_populations(
        data, data, boxes=(0, 1)
    )
    pair.exchange(1, 1.0)
    return pair.to_statistical_particles(0)


@pytest.mark.parametrize("origin", [93, 94])
@pytest.mark.parametrize(
    "count",
    [
        1.0,
        np.nextafter(1.0, 0),
        float.fromhex("0x1.425e26ebdc646p-2"),
        155.0,
        4e307,
    ],
)
def test_detached_floor_shares_a_row_with_another_scale(origin, count):
    """Retain both flanks whether the second fragment shares a parent or not."""
    result = _detach_floor_with_peer(origin, [0.0, count], 1.0)
    box = result.boxes[0]
    tiny = np.finfo(float).tiny
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0], [[tiny, tiny], [0, count]]
    )
    np.testing.assert_array_equal(
        box.packet["exchange_origin"], [93] if origin == 93 else [93, 94]
    )
    assert result.population[0, 0] == count
    result.validate_representation()
    np.testing.assert_allclose(
        result.species_mass_inventory, [[3 * count]], rtol=5e-16, atol=0
    )
    np.testing.assert_allclose(
        result.water_mass_inventory, [0.4 * count], rtol=5e-16, atol=0
    )
    if origin != 93:
        order = np.argsort(box.packet["exchange_origin"])
        np.testing.assert_array_equal(
            box.packet["count"][order] * box.weight[0],
            [np.nextafter(2 * tiny, 0), count],
        )


def test_detached_floor_can_reuse_the_other_flanks_scale():
    """A scale near one cannot recover both endpoints of this second flank."""
    peer = np.array([29 / 16, 21 / 16])
    result = _detach_floor_with_peer(94, peer, 0.625)
    box = result.boxes[0]
    tiny = np.finfo(float).tiny
    np.testing.assert_array_equal(
        box.packet["node_count"] * box.weight[0],
        np.array([[tiny, tiny], peer * 0.625]),
    )
    order = np.argsort(box.packet["exchange_origin"])
    np.testing.assert_array_equal(
        box.packet["count"][order] * box.weight[0],
        [np.nextafter(2 * tiny, 0), peer.sum() * 0.625],
    )


def _multiflank_transport(left, right, targets, *, peer=None, left_peer=None):
    """Exchange two floor parents and optional large peers into one row."""
    # Keep the large peer's physical mass finite so only a trial count can
    # overflow. All parents use the same geometry for regrouping.
    mass = (
        [[0.001, 0.0001], [0.002, 0.0002]]
        if peer is not None
        else [[1.0, 0.1], [2.0, 0.2]]
    )

    def make_box(origin, scale, counts, extra=None):
        groups = np.zeros(len(counts), dtype=int)
        weights = [scale]
        if extra is not None:
            groups = np.concatenate((groups, np.ones(len(extra), dtype=int)))
            counts = np.vstack((counts, extra))
            weights.append(1.0)
        n = len(counts)
        rows = np.arange(len(weights))
        packet = _get_shape_packet(
            np.array([7]),
            np.array([1.0]),
            rows,
            np.ones_like(rows),
            groups,
            np.array([mass] * n),
            counts,
            np.ones(n, dtype=int),
            exchange_origin=origin + rows,
        )
        box = StatisticalParticleBox.from_packet(packet, weight=weights)
        if extra is not None:
            box.role[1] = 2
        return box

    boxes = (
        make_box(93, *left, extra=left_peer),
        make_box(94 if left_peer is None else 95, *right, extra=peer),
    )
    source = StatisticalParticleData(
        boxes, ("organic",), np.ones(2), 1, int(peer is not None)
    )
    np.testing.assert_array_equal(source.population[:, 0], targets)
    pair = StatisticalParticleTransport.from_populations(
        source, source, boxes=(0, 1)
    )
    pair.exchange(1, 1.0)
    return source, pair


def _check_multiflank_detachment(left, right, targets):
    """Check the counts and material inventories of the detached row."""
    tiny = np.finfo(float).tiny
    source, pair = _multiflank_transport(left, right, targets)
    result = pair.to_statistical_particles(0)
    result.validate_representation()
    box = result.boxes[0]
    order = np.argsort(box.packet["exchange_origin"])
    np.testing.assert_array_equal(
        box.packet["exchange_origin"][order], [93, 94]
    )
    np.testing.assert_array_equal(
        box.packet["count"][order] * box.weight[0], targets
    )
    assert np.all(box.packet["node_count"] >= tiny)
    assert np.all(box.packet["node_count"] * box.weight[0] >= tiny)
    np.testing.assert_array_equal(result.charge_inventory, [sum(targets)])
    for field in ("species_mass_inventory", "water_mass_inventory"):
        np.testing.assert_allclose(
            getattr(result, field)[0],
            getattr(source, field).sum(0),
            rtol=5e-16,
            atol=0,
        )
    return box.packet["node_count"] * box.weight[0]


@pytest.mark.parametrize(
    "weight,endpoint,left,right,expected",
    [
        (
            0.3795461612217392,
            "0x1.513eb08686af6p-1021",
            20,
            2,
            "0x1.3fffffffffffep-1017",
        ),
        (
            0.6530363217091771,
            "0x1.8803d3a99c610p-1022",
            39,
            10,
            "0x1.37ffffffffff9p-1016",
        ),
    ],
)
def test_detached_floor_closes_multiple_flanks_per_parent(
    weight, endpoint, left, right, expected
):
    """The rounded parent can be several spacings below its endpoint sum."""
    tiny = np.finfo(float).tiny
    _check_multiflank_detachment(
        (weight, np.full((left, 2), float.fromhex(endpoint))),
        (1.0, np.tile([tiny, np.nextafter(tiny, np.inf)], (right, 1))),
        [float.fromhex(expected), 2 * right * tiny],
    )


def _interior_floor_parents():
    """Return two parents whose live physical endpoints all round to tiny."""
    left = (
        float.fromhex("0x1.49efa7c522ae9p-3"),
        np.full((12, 2), float.fromhex("0x1.8d43c5efb87e3p-1020")),
    )
    right = (
        float.fromhex("0x1.b98b4c9508aabp-1"),
        np.full((39, 2), float.fromhex("0x1.28d9619ed9ccfp-1022")),
    )
    targets = [
        float.fromhex("0x1.7fffffffffffep-1018"),
        float.fromhex("0x1.37ffffffffffbp-1016"),
    ]
    return left, right, targets


def test_detached_floor_finds_an_interior_scale():
    """Neither source scale nor a near-unit weight can encode both parents."""
    left, right, targets = _interior_floor_parents()
    tiny = np.finfo(float).tiny
    for weight, counts in (left, right):
        np.testing.assert_array_equal(counts * weight, tiny)
    physical = _check_multiflank_detachment(left, right, targets)
    np.testing.assert_array_equal(physical, np.full((51, 2), tiny))


def test_detached_floor_skips_overflowing_peer_prefix():
    """A finite scaled parent can have an overflowing sum of stored flanks."""
    peer = np.array(
        [
            [
                float.fromhex("0x1.30cb7b72839cap+1016"),
                float.fromhex("0x1.b73a167702dd0p+1015"),
            ],
            [
                float.fromhex("0x1.58da5e64b0bb6p+1022"),
                float.fromhex("0x1.8fa7ff012e60cp+1021"),
            ],
        ]
    )
    left, right, targets = _interior_floor_parents()
    source, pair = _multiflank_transport(left, right, targets, peer=peer)
    with np.errstate(over="raise"):
        result = pair.to_statistical_particles(0)
        result.validate_representation()
    box = result.boxes[0]
    packet = box.packet
    order = np.argsort(packet["exchange_origin"])
    np.testing.assert_array_equal(
        packet["exchange_origin"][order], [93, 94, 95]
    )
    np.testing.assert_array_equal(
        packet["count"][order] * box.weight[0], [*targets, peer.sum(1).sum()]
    )
    # The accepted scale must also fit the peer before residual correction.
    with np.errstate(over="raise"):
        assert np.isfinite((peer / box.weight[0]).sum(1).sum())
    physical = packet["node_count"] * box.weight[0]
    large = packet["edge_group"] == order[2]
    np.testing.assert_array_equal(
        physical[~large], np.full((51, 2), np.finfo(float).tiny)
    )
    np.testing.assert_allclose(physical[large], peer, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(
        result.charge_inventory, [source.charge_inventory.sum()]
    )
    for field in ("species_mass_inventory", "water_mass_inventory"):
        np.testing.assert_allclose(
            getattr(result, field)[0],
            getattr(source, field).sum(0),
            rtol=1e-15,
            atol=0,
        )


@pytest.mark.parametrize("left_share,right_share", [(0.28, 0.27), (0.35, 0.30)])
def test_detached_floor_checks_complete_row(left_share, right_share):
    """Readers sum all stored parent counts before applying the row scale."""
    maximum = np.finfo(float).max
    left, right, targets = _interior_floor_parents()
    a, b = left_share * maximum, right_share * maximum
    source, pair = _multiflank_transport(
        left,
        right,
        targets,
        left_peer=np.full((1, 2), a / 2),
        peer=np.full((1, 2), b / 2),
    )
    before = pair.get_inventory(0)
    with np.errstate(over="raise", invalid="raise"):
        if left_share == 0.35:
            with pytest.raises(
                ValueError, match="cannot preserve detached row"
            ):
                pair.to_statistical_particles(0)
        else:
            result = pair.to_statistical_particles(0)
            result.validate_representation()
            box = result.boxes[0]
            order = np.argsort(box.packet["exchange_origin"])
            np.testing.assert_array_equal(
                box.packet["count"][order] * box.weight[0],
                [targets[0], a, targets[1], b],
            )
            np.testing.assert_array_equal(result.population, [[a + b, 0.0]])
            np.testing.assert_array_equal(result.number_density, [a + b])
            _, nodes = StatisticalCondensationLayout.from_particles(
                result, quadrature="row"
            )
            np.testing.assert_array_equal(nodes.population, [[a + b]])
            inventory = nodes.masses[0, 0] * nodes.population[0, 0]
            np.testing.assert_allclose(
                inventory,
                [
                    source.species_mass_inventory.sum(),
                    source.water_mass_inventory.sum(),
                ],
                rtol=1e-15,
                atol=0,
            )
    after = pair.get_inventory(0)
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)


def _boundary_transport(weight, counts, mass, *, ordinary_row=False):
    """Create a parent at a count limit and optionally a separate point row."""
    groups = np.zeros(len(counts), dtype=int)
    weights = [weight]
    if ordinary_row:
        counts = np.vstack((counts, [0.0, 3.0]))
        groups = np.append(groups, 1)
        weights.append(2.0)
    n = len(counts)
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1.0]),
        np.arange(len(weights)),
        np.ones(len(weights), dtype=int),
        groups,
        np.tile([mass, 2 * mass], (n, 1, 1)) * (counts > 0)[..., None],
        counts,
        np.ones(n, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=weights)
    source = StatisticalParticleData(
        (box,), ("organic",), np.ones(1), len(weights), 0
    )
    return StatisticalParticleTransport.from_populations(source)


@pytest.mark.parametrize(
    "flanks,ordinary_row", [(1, False), (2, False), (3, False), (1, True)]
)
def test_detached_ceiling_avoids_overflowing_unit_sums(flanks, ordinary_row):
    """A finite weighted sum can overflow if its terms are scaled first."""
    weight = 1.1
    maximum = np.finfo(float).max
    total = maximum / weight
    small = total / 3 - 47 * np.spacing(total / 3)
    counts = np.array([[small, total - small]])
    if flanks > 1:
        counts = np.array([[0.0, small], [0.0, total - small], [0.0, 1.0]])[
            :flanks
        ]
    assert counts.sum(1).sum() * weight == maximum
    pair = _boundary_transport(
        weight, counts, np.array([0.001, 0.0001]), ordinary_row=ordinary_row
    )
    with np.errstate(over="raise", invalid="raise"):
        result = pair.to_statistical_particles(0)
        result.validate_representation()
        box = result.boxes[0]
        assert result.population[0, 0] == maximum
        np.testing.assert_array_equal(
            box.packet["node_count"][:flanks] * box.weight[0], counts * weight
        )
        if ordinary_row:
            assert box.weight[1] == 1.0
            assert result.population[0, 1] == 6.0


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("mode", ["warn", "raise"])
@pytest.mark.parametrize("reverse", [False, True])
def test_detached_ceiling_recovers_from_overflowing_residual(mode, reverse):
    """A finite first sum can need a trial complement that rounds up to inf."""
    weight = 1.1
    maximum = np.finfo(float).max
    small = float.fromhex("0x1.779af0e57310bp+1022")
    large = float.fromhex("0x1.15a6e4a48c490p+1023")
    assert (small + large) * weight == maximum
    assert small * weight + large * weight == np.nextafter(maximum, 0)
    counts = np.array([[0.0, small], [0.0, large]])
    if reverse:
        counts = counts[::-1].copy()
    original = counts.copy()
    pair = _boundary_transport(weight, counts, np.array([0.001, 0.0001]))
    before = pair.get_inventory(0)
    with np.errstate(over=mode, invalid="raise"):
        settings = np.geterr()
        result = pair.to_statistical_particles(0)
        result.validate_representation()
        assert np.geterr() == settings
        np.testing.assert_array_equal(result.population, [[maximum]])
        box = result.boxes[0]
        np.testing.assert_array_max_ulp(
            box.packet["node_count"] * box.weight[0],
            original * weight,
            maxulp=1,
        )
    np.testing.assert_array_equal(counts, original)
    after = pair.get_inventory(0)
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)


def test_detached_ceiling_checks_unit_row_in_reader_order():
    """Eight finite parents sum to infinity only after folding in the weight."""
    maximum = np.finfo(float).max
    weight = 1.1
    shares = np.array([14, 17, 19, 12, 15, 8, 11, 4]) / 100
    counts = shares * (maximum / weight)
    # Pairwise reduction misses the overflow in sequential packet order.
    assert (counts * weight).sum() == maximum
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1.0]),
        np.zeros(8, dtype=int),
        np.ones(8, dtype=int),
        np.arange(8),
        np.array([[[0.0, 0.0], [0.002, 0.0002]]] * 8),
        np.column_stack((np.zeros(8), counts)),
        np.ones(8, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[weight])
    source = StatisticalParticleData((box,), ("organic",), np.ones(1), 1, 0)
    pair = StatisticalParticleTransport.from_populations(source)
    with np.errstate(over="raise", invalid="raise"):
        result = pair.to_statistical_particles(0)
        result.validate_representation()
        np.testing.assert_array_equal(result.population, [[maximum]])
        detached = result.boxes[0]
        np.testing.assert_array_equal(
            detached.packet["count"] * detached.weight[0], counts * weight
        )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "weight,point",
    [(0.559, False), (0.559, True), (np.nextafter(1.0, 2.0), False)],
)
@pytest.mark.parametrize("mode", ["warn", "raise"])
def test_detached_floor_respects_caller_underflow_mode(weight, point, mode):
    """Intentional boundary probes must not change the selected scale."""
    tiny = np.finfo(float).tiny
    counts = np.array([[tiny, 1.5 * tiny]])
    if weight == 0.559:
        counts[:] = np.nextafter(2 * tiny, 0) / weight / 2
    if point:
        counts[0, 0] = 0.0
    pair = _boundary_transport(weight, counts, np.array([10.0, 10.0]))
    with np.errstate(under=mode):
        settings = np.geterr()
        result = pair.to_statistical_particles(0)
        result.validate_representation()
        assert np.geterr() == settings
        np.testing.assert_array_equal(result.boxes[0].weight, [weight])
        np.testing.assert_array_equal(
            result.boxes[0].packet["node_count"], counts
        )


def test_detached_floor_rejects_overflowing_peer_sum_atomically():
    """An overflowing pair sum must not escape the bounded scale search."""
    peer = np.array(
        [
            [
                float.fromhex("0x1.fd5c4fdf6e3f1p+1021"),
                float.fromhex("0x1.6f99d81048e06p+1022"),
            ]
        ]
    )
    _, pair = _multiflank_transport(*_interior_floor_parents(), peer=peer)
    before = pair.get_inventory(0)
    with (
        np.errstate(over="raise"),
        pytest.raises(ValueError, match="cannot preserve detached row"),
    ):
        pair.to_statistical_particles(0)
    after = pair.get_inventory(0)
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)


def test_incompatible_floor_counts_leave_transport_intact():
    """The two weighted sums cannot share a scale with all endpoints normal."""
    _, pair = _multiflank_transport(
        (
            float.fromhex("0x1.3f6b0e0bc6e90p-4"),
            np.full((10, 2), float.fromhex("0x1.9a5898d7637d4p-1019")),
        ),
        (
            float.fromhex("0x1.38a0da0e1820fp-2"),
            np.full((60, 2), float.fromhex("0x1.a3421b8b00710p-1021")),
        ),
        [
            float.fromhex("0x1.3fffffffffffep-1018"),
            float.fromhex("0x1.dfffffffffff4p-1016"),
        ],
    )
    before = pair.get_inventory(0)
    with pytest.raises(ValueError, match="cannot preserve detached row"):
        pair.to_statistical_particles(0)
    after = pair.get_inventory(0)
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)


def test_detached_floor_rejects_an_overflowing_diameter_moment():
    """Finite stored dry mass alone does not guarantee a finite diameter."""
    tiny = np.finfo(float).tiny
    endpoint = np.nextafter(2 * tiny, 0) / 0.559 / 2
    peer = np.ldexp([2.850714611951787, 1.7418640932198508], 1020)

    def make_box(origin, weight, mass, counts):
        packet = _get_shape_packet(
            np.array([7]),
            np.array([1.0]),
            np.array([0]),
            np.array([0]),
            np.array([0]),
            np.array([mass]),
            np.array([counts]),
            np.array([1]),
            exchange_origin=np.array([origin]),
        )
        return StatisticalParticleBox.from_packet(packet, weight=[weight])

    boxes = (
        make_box(93, 0.559, [[1.7, 0.2], [1.9, 0.4]], [endpoint, endpoint]),
        make_box(94, 1.0, [[1.8, 0.1]] * 2, peer),
    )
    source = StatisticalParticleData(boxes, ("organic",), np.ones(2), 1, 0)
    pair = StatisticalParticleTransport.from_populations(
        source, source, boxes=(0, 1)
    )
    pair.exchange(1, 1.0)
    result = pair.to_statistical_particles(0)
    result.validate_representation()
    box = result.boxes[0]
    order = np.argsort(box.packet["exchange_origin"])
    np.testing.assert_array_equal(
        box.packet["count"][order] * box.weight[0],
        [np.nextafter(2 * tiny, 0), peer.sum()],
    )
    physical = box.packet["node_count"] * box.weight[0]
    assert np.all(physical >= tiny)
    # Both peer endpoints are identical spheres of volume 1.8 m³.
    np.testing.assert_allclose(
        box.packet["target"][order[1]], np.cbrt(6 * 1.8 / np.pi), rtol=1e-15
    )
    np.testing.assert_allclose(
        result.species_mass_inventory, [[1.8 * peer.sum()]], rtol=1e-15
    )
    np.testing.assert_allclose(
        result.water_mass_inventory, [0.1 * peer.sum()], rtol=1e-15
    )


@pytest.mark.parametrize(
    "counts,weight,floor",
    [
        ([[0, 5], [0, 1]], 1.01, 0.559),
        ([[0, 1], [0, 5]], 1.1, 0.559),
        ([[2 / 3, 4 / 3]], 1.0, 0.559),
        ([[39 / 7, 78 / 7]], 1.0, 0.7),
        ([[1, np.nextafter(1.0, 2.0)]] * 3, np.nextafter(1.0, 2.0), 1.0),
    ],
)
def test_detached_floor_keeps_peer_inventory(counts, weight, floor):
    """Peer endpoint rounding must retain both materials and the exact count."""
    tiny = np.finfo(float).tiny
    counts = np.array(counts, dtype=float)
    if floor == 1:
        counts *= tiny
    mass = np.zeros((*counts.shape, 3))
    mass[..., 0] = 2.0
    mass[..., 2] = 0.2
    mass[-1, :, :] = [2.0, 0.5, 0.4]
    mass[counts == 0] = 0
    packet = _get_shape_packet(
        np.array([7, 8]),
        np.full(2, 1500.0),
        np.array([0]),
        np.array([2]),
        np.zeros(len(counts), dtype=int),
        mass,
        counts,
        np.ones(len(counts), dtype=int),
        exchange_origin=np.array([94]),
    )
    boxes = (
        _floor_box(floor, 2 if floor == 0.7 else 1, second_species=True),
        StatisticalParticleBox.from_packet(packet, weight=[weight]),
    )
    source = StatisticalParticleData(
        boxes, ("organic", "salt"), np.ones(2), 1, 0
    )
    pair = StatisticalParticleTransport.from_populations(
        source, source, boxes=(0, 1)
    )
    pair.exchange(1, 1.0)
    result = pair.to_statistical_particles(0)
    result.validate_representation()
    box = result.boxes[0]
    order = np.argsort(box.packet["exchange_origin"])
    np.testing.assert_array_equal(
        box.packet["exchange_origin"][order], [93, 94]
    )
    np.testing.assert_array_equal(box.packet["charge"][order], [2, 2])
    np.testing.assert_array_equal(
        box.packet["count"][order] * box.weight[0], source.population[:, 0]
    )
    physical = box.packet["node_count"] * box.weight[0]
    assert np.all(physical[box.packet["node_count"] > 0] >= tiny)
    np.testing.assert_array_max_ulp(physical[1:], counts * weight, maxulp=2)
    for field in (
        "species_mass_inventory",
        "water_mass_inventory",
        "charge_inventory",
    ):
        np.testing.assert_allclose(
            getattr(result, field)[0],
            getattr(source, field).sum(0),
            rtol=1e-15,
            atol=0,
        )


def test_different_floor_weights_in_one_receiver_row():
    """Both parents retain their own physical flank counts at a common scale."""
    boxes = (_floor_box(0.559), _floor_box(0.7, 2))
    boxes[1].packet["exchange_origin"][:] = 94
    source = StatisticalParticleData(boxes, ("organic",), np.ones(2), 1, 0)
    pair = StatisticalParticleTransport.from_populations(
        source, source, boxes=(0, 1)
    )
    pair.exchange(1, 1.0)
    result = pair.to_statistical_particles(0)
    box = result.boxes[0]
    order = np.argsort(box.packet["exchange_origin"])
    np.testing.assert_array_equal(
        box.packet["count"][order] * box.weight[0], source.population[:, 0]
    )
    for field in ("species_mass_inventory", "water_mass_inventory"):
        np.testing.assert_allclose(
            getattr(result, field)[0],
            getattr(source, field).sum(0),
            rtol=1e-15,
            atol=0,
        )


@pytest.mark.parametrize("slots", [[1, 5], [5, 1]])
def test_detachment_closes_a_halfway_sum_in_either_order(slots):
    """The sum of 1.1 and 5.5 rounds below the scaled six-slot total."""
    packet = _get_shape_packet(
        registry=np.array([0]),
        density=np.array([1500.0]),
        row=np.array([0]),
        charge=np.array([1]),
        group=np.array([0, 0]),
        mass=np.array([[[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]])
        * 1e-18,
        count=np.column_stack((np.zeros(2), slots)),
        draws=np.ones(2, dtype=int),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[1.1])
    particles = StatisticalParticleData((box,), ("dry",), np.ones(1), 1, 1)
    transport = StatisticalParticleTransport.from_populations(particles)
    result = transport.to_statistical_particles(0)
    assert result.population.sum() == 6 * 1.1
    np.testing.assert_allclose(
        result.boxes[0].packet["node_count"][:, 1],
        np.array(slots) * 1.1,
        rtol=3e-16,
        atol=0,
    )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("mode", ["warn", "raise"])
@pytest.mark.parametrize(
    "intervals,point", [(3, False), (3, True), (17, False), (4, False)]
)
def test_refinement_at_count_ceiling(intervals, point, mode):
    """Only the uncorrected sum of the rounded subdivisions overflows."""
    total = np.finfo(float).max
    if intervals == 17:
        total = np.nextafter(total, 0)
    counts = [[total / 2, total / 2]]
    masses = [[[1e-18, 1e-19], [2e-18, 2e-19]]]
    if point:
        counts.append([0.0, 1.0])
        masses.append([[0.0, 0.0], [0.0, 1e-19]])
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1.0]),
        np.array([0]),
        np.array([1]),
        np.zeros(len(counts), dtype=int),
        np.array(masses),
        np.array(counts),
        np.full(len(counts), 10),
    )
    box = StatisticalParticleBox.from_packet(packet)
    source = StatisticalParticleData((box,), ("organic",), np.ones(1), 1, 0)
    with np.errstate(over=mode, invalid="raise"):
        settings = np.geterr()
        layout, nodes = StatisticalCondensationLayout.from_particles(
            source, water_index=1, flank_intervals=intervals
        )
        refined = layout.packets[0]
        _validate_shape(refined, 1)
        np.testing.assert_array_equal(refined["count"], [total])
        assert len(refined["node_count"]) == intervals + int(point)
        if point:
            np.testing.assert_array_equal(refined["node_count"][-1], [0, 1])
        for field in ("total", "water"):
            np.testing.assert_allclose(
                refined[field], packet[field], rtol=1e-15, atol=0
            )
        result = layout.restore(nodes, elapsed=0.0)
        result.validate_representation()
        np.testing.assert_array_equal(result.population, [[total]])
        np.testing.assert_array_equal(box.packet["node_count"], counts)
        assert np.geterr() == settings


@pytest.mark.parametrize("invalid", [np.inf, np.nan])
def test_refinement_rejects_nonfinite_flank(invalid):
    """An invalid flank cannot be replaced by the known parent count."""
    counts = np.array([[0.0, invalid]])
    with pytest.raises(ValueError, match="invalid statistical subgroup"):
        _close_subgroup_counts(np.array([0]), counts, np.array([1.0]))
    np.testing.assert_array_equal(counts, [[0.0, invalid]])


def _refinement_source(counts, masses, groups, weight=1.0, *, resolution=None):
    """Build one row with the specified flank order and subgroup identities."""
    n = max(groups) + 1
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1.0]),
        np.zeros(n, dtype=int),
        np.ones(n, dtype=int),
        np.array(groups),
        np.array(masses),
        np.array(counts),
        np.full(len(counts), 10),
        resolution=resolution,
        exchange_origin=np.arange(100, 100 + n),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[weight])
    return StatisticalParticleData((box,), ("organic",), np.ones(1), 1, 0)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("mode", ["warn", "raise"])
@pytest.mark.parametrize(
    "intervals,weight,coincident",
    [
        (3, 1.0, True),
        (4, 1.0, True),
        (5, 1.1, True),
        (3, 1.0, False),
        (4, 1.0, False),
    ],
)
def test_refined_nodes_at_count_ceiling(intervals, weight, coincident, mode):
    """Coincident endpoints keep the packet count through growth and projection."""
    maximum = np.finfo(float).max
    if weight == 1.0:
        counts = [
            float.fromhex("0x1.147ae147ae147p+1023"),
            float.fromhex("0x1.d70a3d70a3d70p+1022"),
        ]
    else:
        counts = [
            float.fromhex("0x1.f6b0df6b0df6ap+1022"),
            float.fromhex("0x1.ac37dac37dac2p+1022"),
        ]
    assert sum(counts) * weight == maximum
    left = np.array([1e-18, 1e-19])
    right = left if coincident else 2 * left
    source = _refinement_source([counts], [[left, right]], [0], weight)
    with np.errstate(over=mode, invalid="raise"):
        layout, nodes = StatisticalCondensationLayout.from_particles(
            source, water_index=1, flank_intervals=intervals
        )
        assert np.isfinite(nodes.population).all()
        if coincident:
            np.testing.assert_array_equal(nodes.population, [[maximum]])
        else:
            assert nodes.population.shape == (1, intervals + 1)
        packet = layout.packets[0]
        np.testing.assert_array_equal(
            packet["resolution"], np.full(intervals, intervals)
        )
        np.testing.assert_array_equal(
            packet["draws"], np.full(intervals, round(10 / intervals))
        )
        restored = layout.restore(nodes, elapsed=0.0)
        np.testing.assert_array_equal(restored.population, [[maximum]])
        nodes.masses[:, :, 1] *= 1.01
        grown = layout.restore(nodes, elapsed=1.0)
        grown.validate_representation()
        np.testing.assert_array_equal(grown.population, [[maximum]])
        np.testing.assert_array_equal(grown.charge_inventory, [maximum])
        np.testing.assert_allclose(
            grown.water_mass_inventory,
            source.water_mass_inventory * 1.01,
            rtol=1e-15,
            atol=0,
        )
        np.testing.assert_allclose(
            grown.species_mass_inventory,
            source.species_mass_inventory,
            rtol=1e-15,
            atol=0,
        )
        projected = compress_shape_packet(grown.boxes[0].packet, mode="flank")
        _validate_shape(projected, 1)
        np.testing.assert_array_equal(projected["count"], [sum(counts)])
        np.testing.assert_array_equal(
            projected["draws"], [packet["draws"].sum()]
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_coincident_node_retry_respects_flank_and_subgroup_order(reverse):
    """A distinct point and an identical mass in another group stay separate."""
    maximum = np.finfo(float).max
    pair = [
        float.fromhex("0x1.147ae147ae147p+1023"),
        float.fromhex("0x1.d70a3d70a3d70p+1022"),
    ]
    mass = [1.0e-18, 1.0e-19]
    counts = [pair, [0.0, 2.0], [0.0, 1.0]]
    masses = [
        [mass, mass],
        [[0.0, 0.0], mass],
        [[0.0, 0.0], [2.0e-18, 2.0e-19]],
    ]
    order = -1 if reverse else 1
    source = _refinement_source(counts[::order], masses[::order], [0, 1, 0])
    with np.errstate(over="raise"):
        layout, nodes = StatisticalCondensationLayout.from_particles(
            source, flank_intervals=3
        )
        np.testing.assert_array_equal(
            nodes.population, [[maximum, 2.0, 1.0][::order]]
        )
        resumed = StatisticalCondensationLayout.from_bytes(
            layout.to_bytes(), nodes, require_initial=True
        )
        nodes.masses[:, :, 1] *= 1.01
        result = resumed.restore(nodes, elapsed=1.0)
        result.validate_representation()
        np.testing.assert_array_equal(
            result.boxes[0].packet["count"], [maximum, 2.0]
        )
        np.testing.assert_array_equal(
            result.boxes[0].packet["exchange_origin"], [100, 101]
        )


def test_coincident_node_keeps_finite_solver_reduction():
    """Ordinary solver counts keep the original checkpoint addition order."""
    source = _refinement_source([[3.24, 2.76]], [[[1.0, 0.1], [1.0, 0.1]]], [0])
    layout, nodes = StatisticalCondensationLayout.from_particles(
        source, flank_intervals=5
    )
    expected = np.cumsum(layout.packets[0]["node_count"].ravel())[-1]
    np.testing.assert_array_equal(nodes.population, [[expected]])
    nodes.masses *= 1.01
    result = layout.restore(nodes, elapsed=1.0)
    np.testing.assert_array_equal(result.population, [[6.0]])


@pytest.mark.parametrize("weight", [1.0, 2.0])
def test_coincident_node_rejects_true_row_overflow(weight):
    """Two valid parents can exceed the range of one row quadrature node."""
    count = 0.8 * np.finfo(float).max / weight
    source = _refinement_source(
        [[0.0, count]] * 2,
        [[[0.0, 0.0], [1.0e-18, 1.0e-19]]] * 2,
        [0, 1],
        weight,
    )
    with np.errstate(over="raise", invalid="raise"):
        with pytest.raises(ValueError, match="nonfinite statistical"):
            StatisticalCondensationLayout.from_particles(
                source, quadrature="row"
            )
        source.validate_representation()
        np.testing.assert_array_equal(
            source.boxes[0].packet["count"], [count, count]
        )


@pytest.mark.parametrize("weight", [1.0, 0.5])
def test_refinement_rejects_insufficient_physical_count(weight):
    """Two minimum endpoints cannot supply four live endpoints."""
    count = np.finfo(float).tiny / weight
    source = _refinement_source(
        [[count, count]], [[[1.0, 0.2], [4.0, 0.4]]], [0], weight
    )
    with pytest.raises(ValueError, match="insufficient count"):
        StatisticalCondensationLayout.from_particles(source, flank_intervals=2)
    source.validate_representation()
    np.testing.assert_array_equal(
        source.population, [[2 * np.finfo(float).tiny]]
    )


@pytest.mark.parametrize(
    "intervals,lines,high,low,weight",
    [
        (3, 5, 10, 9, 1.0),
        (3, 5, 10, 9, 0.5),
        (7, 4, 17, 15, 1.0),
        (7, 4, 17, 15, 0.5),
        (2, 2, 21, 0, 0.559),
    ],
)
def test_refinement_reserves_floor_across_smaller_trailing_flanks(
    intervals, lines, high, low, weight
):
    """Smaller trailing flanks have enough slack to keep all endpoints normal."""
    tiny = np.finfo(float).tiny
    base = intervals * tiny
    values = (
        base + np.array([high] + [low] * (lines - 1)) * np.spacing(base)
    ) / weight
    source = _refinement_source(
        np.column_stack((values, values)),
        [[[1.0, 0.2], [4.0, 0.4]]] * lines,
        [0] * lines,
        weight,
    )
    target = source.population.copy()
    layout, nodes = StatisticalCondensationLayout.from_particles(
        source, flank_intervals=intervals
    )
    refined = layout.packets[0]
    assert np.all(refined["node_count"] * weight >= tiny)
    np.testing.assert_array_equal(refined["count"] * weight, target[0])
    nodes.masses *= 1.01
    result = layout.restore(nodes, elapsed=1.0)
    result.validate_representation()
    np.testing.assert_array_equal(result.population, target)
    for field in ("species_mass_inventory", "water_mass_inventory"):
        np.testing.assert_allclose(
            getattr(result, field),
            getattr(source, field) * 1.01,
            rtol=3e-15,
            atol=0,
        )


def test_coagulation_rate_rejects_undersized_refinement():
    """Three minimum counts cannot fill four endpoints at unit weight."""
    count = 1.5 * np.finfo(float).tiny
    source = _refinement_source(
        [[count, count], [3.0, 3.0]],
        [[[1e-18, 2e-19], [4e-18, 4e-19]]] * 2,
        [0, 1],
    )
    state = _build_test_aerosol(source)
    before = source.copy().boxes[0]
    strategy = BrownianCoagulationStrategy("particle_resolved")
    fine = Coagulation(strategy, statistical_flank_intervals=2)
    with pytest.raises(ValueError, match="insufficient count"):
        fine.rate(state)
    assert state.particles is source
    box = source.boxes[0]
    np.testing.assert_equal(box.packet, before.packet)
    np.testing.assert_array_equal(box.weight, before.weight)
    np.testing.assert_array_equal(box.rng, before.rng)
    assert box.clock == before.clock
    coarse = Coagulation(strategy, statistical_flank_intervals=1)
    assert np.isfinite(coarse.rate(state)).all()


@pytest.fixture(params=[0.5, 0.559])
def weighted_floor_source(request):
    """A downward residual at half weight or a tie at the prefix floor."""
    weight = request.param
    if weight == 0.5:
        base = 3 * np.finfo(float).tiny
        values = (base + np.array([10, 9, 9, 9, 9]) * np.spacing(base)) / weight
        resolution = None
    else:
        # The first flank already sits at the physical minimum. The next
        # subtotal is attainable only by increasing that prefix one spacing.
        values = [
            float.fromhex("0x1.c9f5ecc401d4ep-1022"),
            float.fromhex("0x1.57787193015f5p-1020"),
            float.fromhex("0x1.5778719301600p-1020"),
        ]
        resolution = np.array([3, 3, 1])
    return _refinement_source(
        np.column_stack((values, values)),
        [[[1.0, 0.2], [4.0, 0.4]]] * len(values),
        [0] * len(values),
        weight,
        resolution=resolution,
    )


def test_weighted_floor_coagulation(weighted_floor_source):
    """Retiring the final cohort must leave all surviving endpoints valid."""
    layout = StatisticalCoagulationLayout.from_particles(
        weighted_floor_source, flank_intervals=3
    )
    box = weighted_floor_source.boxes[0]
    np.testing.assert_array_equal(
        layout.packets[0]["count"], box.packet["count"]
    )
    mass, count, charge, _ = layout.box_arrays(0)
    count[-1] = 0.0
    restored = layout.restore_box(
        0, mass, count, charge, np.arange(len(count)), elapsed=1.0
    )
    restored.validate(1, 1, 0)


def test_weighted_floor_prepared_endpoints(weighted_floor_source):
    """All physical endpoints must be normal before backend preparation."""
    collision = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_flank_intervals=3,
    )
    state = _build_test_aerosol(weighted_floor_source)
    nodes, labels = build_endpoints(state, None, collision, None)
    size = np.count_nonzero(labels[0, :, 3])
    assert size == (
        15 if weighted_floor_source.boxes[0].weight[0] == 0.5 else 5
    )
    assert np.all(
        nodes.particles.population[0, : 2 * size] >= np.finfo(float).tiny
    )


def test_weighted_floor_condensation(weighted_floor_source):
    """Growth preserves the exact parent count despite the rounding tie."""
    target = weighted_floor_source.population.copy()
    layout, nodes = StatisticalCondensationLayout.from_particles(
        weighted_floor_source, flank_intervals=3
    )
    nodes.masses *= 1.01
    result = layout.restore(nodes, elapsed=1.0)
    result.validate_representation()
    np.testing.assert_array_equal(result.population, target)


def test_weighted_floor_transport(weighted_floor_source):
    """Reconcile independently rounded uniform endpoints at the trial scale."""
    box = weighted_floor_source.boxes[0]
    packet = box.packet
    parts = 3 // packet["resolution"]
    trial = np.repeat(packet["node_count"] / parts[:, None], parts, axis=0)
    _close_floor_counts(
        np.zeros(len(trial), dtype=int), trial, packet["count"], box.weight[0]
    )
    assert np.all(trial * box.weight[0] >= np.finfo(float).tiny)
    assert np.cumsum(trial.sum(1))[-1] == packet["count"][0]


@pytest.mark.parametrize("reverse", [False, True])
def test_weighted_floor_triangle_refinement(reverse):
    """A rounded complement must leave the smaller endpoint normal."""
    weight = 0.5682780595011607
    minimum = float.fromhex("0x1.c27bd36e9011dp-1022")
    count = 5 * minimum
    pair = [count, 2 * count] if reverse else [2 * count, count]
    source = _refinement_source([pair], [[[1.0, 0.2], [4.0, 0.4]]], [0], weight)
    layout, nodes = StatisticalCondensationLayout.from_particles(
        source, flank_intervals=5
    )
    refined = layout.packets[0]
    assert np.all(refined["node_count"] >= minimum)
    np.testing.assert_array_equal(refined["count"], [sum(pair)])
    nodes.masses *= 1.01
    result = layout.restore(nodes, elapsed=1.0)
    np.testing.assert_array_equal(result.population, source.population)
    for field in ("species_mass_inventory", "water_mass_inventory"):
        np.testing.assert_allclose(
            getattr(result, field),
            getattr(source, field) * 1.01,
            rtol=3e-15,
            atol=0,
        )
    state = _build_test_aerosol(source)
    process = Coagulation(
        BrownianCoagulationStrategy("particle_resolved"),
        statistical_flank_intervals=5,
    )
    assert np.isfinite(process.rate(state)).all()
    endpoints, _ = build_endpoints(state, None, process, None)
    assert np.all(
        endpoints.particles.population[0, :10] >= np.finfo(float).tiny
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_weighted_floor_triangle_transport(reverse):
    """At a scale change the larger side has twice the smaller side's spacing."""
    weight = 0.5682780595011607
    minimum = float.fromhex("0x1.c27bd36e9011dp-1022")
    pair = np.array([[minimum, 2 * minimum], [minimum, minimum]])
    if reverse:
        pair = pair[:, ::-1].copy()
    target = np.nextafter(pair[0].sum() + pair[1].sum(), 0)
    _close_floor_counts(np.array([0, 0]), pair, np.array([target]), weight)
    assert np.all(pair >= minimum)
    assert np.all(pair * weight >= np.finfo(float).tiny)
    assert pair[0].sum() + pair[1].sum() == target
    np.testing.assert_array_equal(pair[1], [minimum, minimum])


@pytest.mark.parametrize("intervals,steps,ratio", [(6, 2, 2), (10, 7, 1)])
def test_refinement_shares_residual_at_normal_floor(intervals, steps, ratio):
    """Concentrating all the rounding error on one endpoint can underflow."""
    tiny = np.finfo(float).tiny
    count = intervals * tiny + steps * np.spacing(intervals * tiny)
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.array([0]),
        np.array([2]),
        np.array([0]),
        np.array([[[1.0, 0.2], [4.0, 0.4]]]),
        np.array([[count, ratio * count]]),
        np.array([12]),
    )
    box = StatisticalParticleBox.from_packet(packet)
    source = StatisticalParticleData((box,), ("organic",), np.ones(1), 1, 0)
    layout, nodes = StatisticalCondensationLayout.from_particles(
        source, quadrature="flank", flank_intervals=intervals
    )
    result = layout.restore(nodes, elapsed=1.0)
    result.validate_representation()
    assert np.all(result.boxes[0].packet["node_count"] >= tiny)
    assert result.population[0, 0] == count + ratio * count


def test_refinement_keeps_trace_water_on_a_small_point_flank():
    """The last flank alone carries water and needs no subdivision."""
    packet = _get_shape_packet(
        registry=np.array([0]),
        density=np.array([1500.0]),
        row=np.array([0]),
        charge=np.array([1]),
        group=np.array([0, 0]),
        mass=np.array([[[1.0, 0.0], [2.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]])
        * 1e-18,
        count=np.array([[2 / 3, 4 / 3], [0.0, 1e-15]]),
        draws=np.array([7, 1]),
        exchange_origin=np.array([93]),
    )
    refined = _refine_flanks(packet, 7)
    _validate_shape(refined, 1)
    np.testing.assert_array_equal(refined["node_count"][-1], [0.0, 1e-15])
    projected = compress_shape_packet(refined, mode="subgroup")
    np.testing.assert_array_equal(projected["exchange_origin"], [93])
    np.testing.assert_array_equal(projected["count"], [2.0 + 1e-15])
    np.testing.assert_allclose(projected["water"], [1e-33], rtol=1e-15, atol=0)


def test_default_rank_coarsened_shape_reduces_nodes_and_conserves_inventory():
    """Default max_ranks=1 gives <=3 nodes/subgroup with exact inventory."""
    _, fit = _make_multispecies_plume()
    v3_packet = fit.boxes[0].packet
    n_subgroups = len(v3_packet["count"])

    compact = _get_condensation_shape(v3_packet)
    full = _get_condensation_shape(v3_packet, max_ranks=9)

    assert len(compact["edge_group"]) <= 2 * n_subgroups
    assert len(compact["edge_group"]) < len(full["edge_group"]) / 4

    # Check exact conservation of number, dry species, water, and charge.
    compact_pop = fit.copy()
    compact_pop.boxes[0].packet = compact
    compact_pop.validate_representation()
    np.testing.assert_allclose(
        compact_pop.population.sum(), fit.population.sum(), rtol=1e-14
    )
    np.testing.assert_allclose(
        compact_pop.species_mass_inventory,
        fit.species_mass_inventory,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        compact_pop.water_mass_inventory, fit.water_mass_inventory, rtol=1e-13
    )
    np.testing.assert_allclose(
        compact_pop.charge_inventory, fit.charge_inventory, rtol=1e-13
    )


@pytest.mark.parametrize("mode", ["flank", "subgroup", "row"])
def test_compress_shape_packet_caps_growth_and_conserves_exact_inventories(
    mode,
):
    """Compressing a refined v4 packet bounds edges/nodes with exact closure."""
    _, fit = _make_multispecies_plume()
    refined = _refine_flanks(_get_condensation_shape(fit.boxes[0].packet), 8)
    compressed = compress_shape_packet(refined, mode=mode)

    def budgets(packet):
        """Collect budgets by the physical classes the projection retains."""
        totals = {}
        for group, draws in zip(
            packet["edge_group"], packet["draws"], strict=True
        ):
            key = (
                (packet["row"][group], packet["charge"][group])
                if mode == "row"
                else group
            )
            totals[key] = totals.get(key, 0) + int(draws)
        return totals

    assert budgets(compressed) == budgets(refined)

    pop = fit.copy()
    pop.boxes[0].packet = compressed
    pop.validate_representation()

    n_subgroups = len(fit.boxes[0].packet["count"])
    n_rows = len(fit.boxes[0].weight)
    if mode == "flank":
        assert len(compressed["edge_group"]) <= 2 * n_subgroups
        first = pop.materialize(0, seed=11)
        np.testing.assert_array_equal(
            first.masses, pop.materialize(0, seed=11).masses
        )
        assert not np.array_equal(
            first.masses, pop.materialize(0, seed=12).masses
        )
        np.testing.assert_allclose(
            first.species_mass_inventory[0],
            np.r_[fit.species_mass_inventory[0], fit.water_mass_inventory],
            rtol=1e-13,
            atol=0,
        )
    elif mode == "subgroup":
        assert len(compressed["edge_group"]) == n_subgroups
    elif mode == "row":
        # At most one node per (row, charge) class.
        assert len(compressed["edge_group"]) <= 3 * n_rows

    np.testing.assert_allclose(
        pop.population.sum(), fit.population.sum(), rtol=1e-13
    )
    np.testing.assert_allclose(
        pop.species_mass_inventory, fit.species_mass_inventory, rtol=1e-13
    )
    np.testing.assert_allclose(
        pop.water_mass_inventory, fit.water_mass_inventory, rtol=1e-13
    )
    np.testing.assert_allclose(
        pop.charge_inventory, fit.charge_inventory, rtol=1e-13
    )


def _budget_packet(draws, groups):
    """Give unit-count point flanks independent integer sample budgets."""
    n = len(draws)
    mass = np.zeros((n, 2, 2))
    mass[:, 1] = [1e-18, 0.5e-18]
    packet = _get_shape_packet(
        registry=np.array([0]),
        density=np.array([1500.0]),
        row=np.zeros(max(groups) + 1, dtype=int),
        charge=np.ones(max(groups) + 1, dtype=int),
        group=np.array(groups),
        mass=mass,
        count=np.column_stack((np.zeros(n), np.ones(n))),
        draws=draws,
    )
    _validate_shape(packet, 1)
    return packet


@pytest.mark.parametrize("mode", ["flank", "subgroup", "row"])
@pytest.mark.parametrize("first", [2**53, 2**63, 2**64 - 4])
def test_unsigned_draw_budget_is_exact(mode, first):
    """Inspect stored integers only, including the uint64 upper boundary."""
    packet = _budget_packet(np.array([first, 1, 2], np.uint64), [0, 0, 0])
    result = compress_shape_packet(packet, mode=mode)
    _validate_shape(result, 1)
    assert result["draws"].tolist() == [first + 3]


@pytest.mark.parametrize("mode", ["flank", "subgroup", "row"])
def test_draw_budget_overflow_per_projected_segment(mode):
    """Neither a subgroup nor a merged row can wrap to a valid small sum."""
    draws = np.array([2**62] * 4 + [3], dtype=np.int64)
    groups = list(range(5)) if mode == "row" else [0] * 5
    packet = _budget_packet(draws, groups)
    with pytest.raises(OverflowError, match="draw"):
        compress_shape_packet(packet, mode=mode)
    if mode == "row":
        # The same five budgets remain representable as separate segments.
        result = compress_shape_packet(packet, mode="subgroup")
        np.testing.assert_array_equal(result["draws"], draws)


@pytest.mark.parametrize("kept", [1, 2**63])
def test_mixed_flank_draw_budgets(kept):
    """Unprojected flanks keep separate budgets even if their sum overflows."""
    packet = _budget_packet(
        np.array([1, 1, 1, kept, kept], np.uint64), [0, 0, 0, 1, 1]
    )
    result = compress_shape_packet(packet, mode="flank")
    _validate_shape(result, 1)
    assert result["draws"].tolist() == [3, kept, kept]


def test_draw_repeats_check_combined_index_range_without_sampling():
    """A representable packet can exceed the index range for one sample."""
    limit = np.iinfo(np.intp).max
    draws = np.array([limit - 1, 1], dtype=np.uint64)
    repeats = _get_draw_repeats(draws)
    assert repeats.dtype == np.intp
    assert repeats.tolist() == [limit - 1, 1]
    with pytest.raises(OverflowError, match="draw total"):
        _get_draw_repeats(np.array([limit, 1], dtype=np.uint64))
    with pytest.raises(OverflowError, match="draw total"):
        _get_draw_repeats(np.array([2**62] * 4 + [3], dtype=np.int64))


@pytest.fixture(params=["subgroup", "row"])
def mixed_budgets(request):
    """Project signed draws past int64 in one box and leave its peer alone."""
    packets = (
        _budget_packet(np.array([2**62, 2**62 + 1, 1]), [0, 0, 1]),
        _budget_packet(np.array([7]), [0]),
    )
    particles = StatisticalParticleData(
        tuple(
            StatisticalParticleBox.from_packet(p, weight=[4]) for p in packets
        ),
        ("dry",),
        np.ones(2),
        2,
        2,
    )
    layout, nodes = StatisticalCondensationLayout.from_particles(
        particles, quadrature=request.param
    )
    nodes.masses[0, :, 1] *= 1.01
    result = layout.restore(nodes, elapsed=1.0)
    large = [2**63 + 1, 1] if request.param == "subgroup" else [2**63 + 2]
    assert result.boxes[0].packet["draws"].tolist() == large
    return result, large


@pytest.mark.parametrize("parcel", [0, 1])
def test_mixed_budgets_detach(mixed_budgets, parcel):
    """An empty selection from the other source cannot change the budget."""
    particles, large = mixed_budgets
    session = StatisticalParticleTransport.from_populations(
        particles, particles, boxes=(0, 1)
    )
    detached = session.to_statistical_particles(parcel)
    assert detached.boxes[0].packet["draws"].tolist() == (
        large if parcel == 0 else [7]
    )
    np.testing.assert_array_equal(
        detached.species_mass_inventory,
        particles.species_mass_inventory[[parcel]],
    )


@pytest.mark.parametrize("network", [False, True])
def test_mixed_budgets_exchange(mixed_budgets, network):
    """The receiver keeps both donor and local budgets after transfer."""
    particles, large = mixed_budgets
    if network:
        StatisticalExchange(((0, 1, 0.25),)).apply(particles, 1.0)
        receiver = particles.boxes[1]
    else:
        pair = StatisticalParticleTransport.from_populations(
            particles, particles, boxes=(0, 1)
        )
        pair.exchange(0, 0.25)
        receiver = pair.to_statistical_particles(1).boxes[0]
    assert sorted(receiver.packet["draws"].tolist()) == sorted([*large, 7])
    np.testing.assert_allclose(
        receiver.get_row_inventory().sum(), 7e-18, rtol=1e-14
    )


def test_mixed_budgets_emission(mixed_budgets):
    """Adding a source point appends one draw without converting parents."""
    particles, large = mixed_budgets
    emit_statistical_particles(
        particles, 1, [7e-20, 2e-20], charge=3, maximum_slot_weight=2
    )
    assert particles.boxes[0].packet["draws"].tolist() == [*large, 1]
    np.testing.assert_array_equal(particles.population.sum(1), [13, 5])


def test_mixed_budgets_coagulation(mixed_budgets):
    """One self-collision leaves the parent and a point daughter."""
    particles, large = mixed_budgets
    layout = StatisticalCoagulationLayout.from_particles(particles)
    mass, count, charge, _ = layout.box_arrays(0)
    count[0] -= 2
    result = layout.restore_box(
        0,
        np.vstack((mass, 2 * mass[0])),
        np.r_[count, 1],
        np.r_[charge, 2],
        np.r_[np.arange(len(count)), -1],
        elapsed=1.0,
    )
    assert result.packet["draws"].tolist() == [*large, 1]
    np.testing.assert_allclose(
        result.get_row_inventory().sum(), 12e-18, rtol=1e-14
    )


@pytest.mark.parametrize(
    "incoming, split", [(7, 4), (5, 2), (2**64 - 1, 2**63)]
)
def test_mixed_budgets_refine_after_exchange(mixed_budgets, incoming, split):
    """Refining an incoming broad flank must not narrow local point budgets."""
    particles, large = mixed_budgets
    peer = particles.boxes[1]
    packet = peer.packet
    peer.packet = _get_shape_packet(
        packet["registry"],
        packet["rho"],
        packet["row"],
        packet["charge"],
        packet["edge_group"],
        np.array([[[1, 1], [2, 1]]]) * 1e-18,
        np.array([[0.5, 0.5]]),
        np.array([incoming], dtype=np.uint64),
    )
    StatisticalExchange(((1, 0, 0.25),)).apply(particles, 1.0)
    layout, _ = StatisticalCondensationLayout.from_particles(
        particles, flank_intervals=2
    )
    assert layout.packets[0]["draws"].tolist() == [*large, split, split]


def test_mixed_budgets_signed_endpoint_labels(mixed_budgets):
    """A coupled workspace must reject a budget outside its signed labels."""
    particles, _ = mixed_budgets
    state = _build_test_aerosol(particles)
    with pytest.raises(OverflowError, match="draw"):
        build_endpoints(state, None, None, None)
    particles.boxes[0].packet["draws"][0] = 2**53 + 1
    _, labels = build_endpoints(state, None, None, None)
    assert labels[0, 0, 2] == 2**53 + 1


@pytest.mark.parametrize("quadrature", ["subgroup", "row"])
@pytest.mark.parametrize("weights", [(1024.0, 1024.0), (0.25, 7.5), (1e9, 1e9)])
def test_compression_keeps_draws_independent_of_multiplicity(
    quadrature, weights
):
    """Two exact members stay two diagnostics across detachment and growth."""
    source = ParticleData(
        masses=np.array([[[1e-18, 2e-18], [2e-18, 3e-18]]]),
        population=np.array([weights]),
        density=np.array([1500.0, 1000.0]),
        charge=np.array([[1.0, -1.0]]),
        volume=np.array([sum(weights) / 2e9]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        source, species=("dry",), water_index=1, capacity=2, buffer_capacity=2
    )
    detached = StatisticalParticleTransport.from_populations(
        fit
    ).to_statistical_particles(0)
    for particles in (fit, detached):
        for step in (1, 2):
            layout, nodes = StatisticalCondensationLayout.from_particles(
                particles, water_index=1, quadrature=quadrature
            )
            nodes.masses[:, :, 1] *= 1.01
            particles = layout.restore(nodes, elapsed=1.0)
            box = particles.boxes[0]
            np.testing.assert_array_equal(box.packet["draws"], [1, 1])
            np.testing.assert_array_equal(particles.population[0, :2], weights)
            np.testing.assert_allclose(
                particles.number_density, [2e9], rtol=1e-14
            )
            np.testing.assert_array_equal(
                particles.charge_inventory, [weights[0] - weights[1]]
            )
            expected = source.species_mass_inventory[0] * [1, 1.01**step]
            np.testing.assert_allclose(
                particles.species_mass_inventory[0], expected[:1], rtol=1e-14
            )
            np.testing.assert_allclose(
                particles.water_mass_inventory, expected[1:], rtol=1e-14
            )
            # At large multiplicities only inspect the stored budget.
            if max(weights) <= 1024:
                rng = box.rng.copy()
                sample = particles.materialize(0, seed=11)
                np.testing.assert_array_equal(
                    sample.population, source.population
                )
                np.testing.assert_array_equal(sample.charge, source.charge)
                np.testing.assert_allclose(
                    sample.species_mass_inventory[0], expected, rtol=1e-14
                )
                np.testing.assert_array_equal(box.rng, rng)


@pytest.mark.parametrize("quadrature", ["flank", "subgroup", "row"])
def test_layout_quadrature_modes_round_trip_bytes_and_condensation(quadrature):
    """Layout serialization and condensation preserve closure in all modes."""
    _, fit = _make_multispecies_plume(n_members=600, capacity=48)
    layout, nodes = StatisticalCondensationLayout.from_particles(
        fit, water_index=3, quadrature=quadrature
    )
    payload = layout.to_bytes()
    restored_layout = StatisticalCondensationLayout.from_bytes(
        payload, nodes, require_initial=True
    )
    assert restored_layout.quadrature == quadrature

    live = nodes.population > 0
    nodes.masses[live, 0] += 1e-19
    evolved = restored_layout.restore(nodes, 1.0)
    evolved.validate_representation()
    expected_gain = (nodes.population[live] * 1e-19).sum()
    np.testing.assert_allclose(
        evolved.species_mass_inventory[0, 0] - fit.species_mass_inventory[0, 0],
        expected_gain,
        rtol=1e-13,
    )


def test_condensation_cdf_and_mass_closure_with_coarsened_nodes():
    """Coarsened subgroup flanks track resolved condensation CDFs closely."""
    resolved, fit = _make_multispecies_plume(n_members=2000, capacity=64)
    gas = GasData(
        name=["organic"],
        concentration=np.array([[1e-7]]),
        molar_mass=np.array([0.15]),
        partitioning=np.array([True]),
    )
    env = EnvironmentData(
        temperature=np.array([295.0]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.ones((1, 1)),
    )
    strat = CondensationIsothermal(
        molar_mass=gas.molar_mass.copy(),
        diffusion_coefficient=np.array([8e-6]),
        accommodation_coefficient=np.array([0.8]),
        activity_strategy=ActivityIdealMolar(
            np.array([0.15, 0.132, 0.012, 0.018])
        ),
        surface_strategy=SurfaceStrategyVolume(
            density=1400.0, surface_tension=0.05
        ),
        vapor_pressure_strategy=ConstantVaporPressureStrategy(np.array([1e-4])),
        species_map=CondensationSpeciesMap(("organic",), ((0, 0),)),
        update_gases=True,
    )
    proc = MassCondensation(strat, statistical_water_index=3)
    res_aero = Aerosol(
        particles=resolved.copy(), gas=gas.copy(), environment=env.copy()
    )
    stat_aero = Aerosol(
        particles=fit.copy(), gas=gas.copy(), environment=env.copy()
    )
    org_before = (
        stat_aero.particles.species_mass_inventory[0, 0]
        + stat_aero.gas.concentration[0, 0] * stat_aero.particles.volume[0]
    )
    proc.execute(res_aero, 2.0, sub_steps=4)
    proc.execute(stat_aero, 2.0, sub_steps=4)
    org_after = (
        stat_aero.particles.species_mass_inventory[0, 0]
        + stat_aero.gas.concentration[0, 0] * stat_aero.particles.volume[0]
    )
    assert abs(org_after - org_before) / org_before <= 1e-11
    np.testing.assert_allclose(
        stat_aero.particles.population.sum(),
        fit.population.sum(),
        rtol=1e-14,
    )

    d_grid = np.geomspace(20e-9, 2e-6, 30)
    f_grid = np.linspace(0.0, 1.0, 21)
    stat_cdfs = stat_aero.particles.get_distributions(0, d_grid, f_grid)
    res_m = res_aero.particles.masses[0, :, :3]
    res_w = res_aero.particles.population[0]
    res_d = np.cbrt(
        (6.0 / np.pi) * (res_m @ (1.0 / res_aero.particles.density[:3]))
    )
    res_num_cdf = np.array([res_w[res_d <= c].sum() for c in d_grid])
    diam_err = np.max(
        np.abs(
            stat_cdfs["number"] / stat_cdfs["number"][-1]
            - res_num_cdf / res_num_cdf[-1]
        )
    )
    assert diam_err < 0.02


def test_detached_ranks_count_toward_pair_and_parcel_budgets():
    """The same row budget can require many more cohorts after detachment."""
    _, fit = _make_multispecies_plume()
    session = StatisticalParticleTransport.from_populations(fit)
    detached = session.to_statistical_particles(0)
    StatisticalCoagulationLayout.from_particles(fit)
    with pytest.raises(OverflowError, match="pair budget"):
        StatisticalCoagulationLayout.from_particles(detached)

    vapors = (
        ParcelVapor("organic", 0, 0.15, 0.73, 298.15, 8.7e5, 7e-6),
        ParcelVapor("water", 3, 0.01801528, 3169.0, 298.15, 2.5e6, 2.11e-5),
    )
    compact, _ = _bind_parcel_layout(fit, vapors, 3, 1, "auto")
    selected, nodes = _bind_parcel_layout(detached, vapors, 3, 1, "auto")
    _, full = _bind_parcel_layout(detached, vapors, 3, 1, "flank")
    assert compact.quadrature == "flank"
    assert selected.quadrature == "subgroup"
    packet = detached.boxes[0].packet
    assert len(packet["draws"]) > 2 * len(packet["row"])
    assert selected.packets[0]["draws"].sum() == packet["draws"].sum()
    assert nodes.n_particles == len(fit.boxes[0].packet["count"])
    assert full.n_particles > nodes.n_particles
    for population in (nodes, full):
        np.testing.assert_allclose(
            population.population.sum(),
            fit.population.sum(),
            rtol=1e-13,
            atol=0,
        )


def test_rising_parcel_auto_quadrature_stays_below_dense_ros3_cap():
    """512-row 2-vapor rising parcel stays well below the 32 MiB ROS3 cap."""
    rng = np.random.default_rng(123)
    n_members = 4000
    diam = rng.lognormal(np.log(120e-9), 0.4, n_members)
    vol = (np.pi / 6.0) * diam**3
    f_org = rng.beta(3.0, 3.0, n_members)
    f_so4 = 1.0 - f_org
    dry = vol * (f_org * 1400.0 + f_so4 * 1770.0)
    masses = np.column_stack([dry * 0.2, dry * f_org, dry * f_so4])
    resolved = ParticleData(
        masses=masses[None],
        population=np.full((1, n_members), 1e4),
        charge=np.zeros((1, n_members)),
        density=np.array([1000.0, 1400.0, 1770.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("organic", "sulfate"),
        water_index=0,
        capacity=512,
        attempts=0,
    )
    water = ParcelVapor("water", 0, 0.01801528, 3169.0, 298.15, 2.5e6, 2.11e-5)
    organic = ParcelVapor("organic", 1, 0.15, 0.73, 298.15, 8.7e5, 7e-6)
    gas = GasData(
        name=["organic", "water"],
        molar_mass=np.array([0.15, 0.01801528]),
        concentration=np.array([[1e-5, 1.5e-2]]),
        partitioning=np.array([True, True]),
    )
    env = EnvironmentData(
        temperature=np.array([298.15]),
        pressure=np.array([101325.0]),
        saturation_ratio=np.array([[1.0, 1.0]]),
    )
    aero = Aerosol(particles=fit, gas=gas, environment=env)
    handoff = StatisticalParcelHandoff(
        aero,
        vapors=(organic, water),
        activity_strategy=ActivityIdealMass(),
    )
    n_coord = 2 + len(handoff.initial.number) * 2
    dense_bytes = n_coord**2 * 8
    assert dense_bytes < 16 * 1024**2  # Well below the 32 MiB cap
    np.testing.assert_allclose(
        handoff.initial.number.sum(), fit.population.sum(), rtol=1e-13
    )

    # Disabled vapor lanes still allocate ROS3 Jacobian coordinates and must
    # be counted in the auto-quadrature node budget.
    disabled_organic = ParcelVapor(
        "organic", 1, 0.15, 0.73, 298.15, 8.7e5, 7e-6, enabled=False
    )
    gas_disabled = GasData(
        name=["organic", "water"],
        molar_mass=np.array([0.15, 0.01801528]),
        concentration=np.array([[1e-5, 1.5e-2]]),
        partitioning=np.array([False, True]),
    )
    aero_disabled = Aerosol(
        particles=fit.copy(), gas=gas_disabled, environment=env.copy()
    )
    handoff_disabled = StatisticalParcelHandoff(
        aero_disabled,
        vapors=(disabled_organic, water),
        activity_strategy=ActivityIdealMass(),
    )
    n_coord_disabled = 2 + len(handoff_disabled.initial.number) * 2
    assert n_coord_disabled**2 * 8 < 16 * 1024**2
