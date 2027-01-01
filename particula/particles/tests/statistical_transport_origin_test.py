"""Finite collision partners across statistical transport and detachment."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import citations
from particula.dynamics import BrownianCoagulationStrategy, Coagulation
from particula.dynamics.coagulation.brownian_kernel import (
    get_brownian_kernel_via_system_state,
)
from particula.dynamics.coagulation.tests.statistical_coagulation_test import (
    _process,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles.statistical_exchange import StatisticalExchange
from particula.particles.statistical_transport_archive import (
    load_statistical_transport,
    save_statistical_transport,
)
from particula.particles.tests.statistical_packet_ops_test import (
    _make_flank_population,
)
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
)
from particula.particles.tests.statistical_transport_test import (
    _on_backend,
    _read_session,
)

_MASS = np.array([[1e-18, 2e-18], [8e-18, 4e-18]])
_DENSITY = np.array([1500.0, 1770.0])
_HALF = StatisticalExchange(((10, 3, 0.5), (3, 10, 0.5)))


def _network():
    """Start with two members of each type at different sample volumes."""
    resolved = ParticleData(
        masses=_MASS[:, None, :].copy(),
        population=np.full((2, 1), 2.0),
        charge=np.zeros((2, 1)),
        density=_DENSITY.copy(),
        volume=np.array([0.8, 1.6]),
        distribution_type="particle_resolved",
    )
    particles = StatisticalParticleData.from_resolved(
        resolved, species=("org", "sulfate"), capacity=4, buffer_capacity=4
    )
    particles.box_ids = (10, 3)
    return particles


def _detach(session, order):
    """Rebuild the physical network from independently owned outputs."""
    right = session.to_statistical_particles(order[1])
    left = session.to_statistical_particles(order[0])
    return StatisticalParticleData(
        (left.boxes[0], right.boxes[0]),
        session.species,
        np.concatenate([left.volume, right.volume]),
        capacity=4,
        buffer_capacity=4,
        box_ids=left.box_ids + right.box_ids,
    )


def _check_rates(particles, members):
    """Each type has n members, giving n² cross pairs and n(n-1)/2 per type."""
    assert particles.box_ids == (10, 3)
    assert_array_equal(particles.volume, [0.8, 1.6])
    assert_array_equal(particles.population.sum(1), 2 * members)
    assert_allclose(
        particles.species_mass_inventory,
        members[:, None] * _MASS.sum(0),
        rtol=2e-15,
        atol=0,
    )
    aerosol = _build_test_aerosol(particles)
    aerosol.environment.temperature[:] = 295.0
    aerosol.environment.pressure[:] = 101325.0
    cross = members**2
    within = members * np.maximum(members - 1, 0) / 2
    volume = particles.volume
    assert_allclose(
        _process().rate(aerosol),
        -(cross + 2 * within) / volume**2,
        rtol=2e-14,
        atol=0,
    )
    # Reference two-particle kernel on the original materials, independent
    # of the statistical layout, its quadrature and its pair correction.
    kernel = get_brownian_kernel_via_system_state(
        np.cbrt(3 * (_MASS / _DENSITY).sum(1) / (4 * np.pi)),
        _MASS.sum(1),
        295.0,
        101325.0,
        algorithm_mode="reference",
    )
    expected = -(cross * kernel[0, 1] + within * kernel.trace()) / volume**2
    process = Coagulation(BrownianCoagulationStrategy("particle_resolved"))
    assert_allclose(process.rate(aerosol), expected, rtol=2e-14, atol=0)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_idle_transport_preserves_next_closed_exchange(order):
    """Two half exchanges leave one cross pair in each box (issue 2768)."""
    direct = _network()
    _HALF.apply(direct, 1.0)
    with citations.collect() as idle:
        session = StatisticalParticleTransport.from_populations(
            direct, direct, boxes=order
        )
        detached = _detach(session, order)
    assert idle.cite().snapshots() == ()
    for state in (direct, detached):
        _HALF.apply(state, 1.0)
        _check_rates(state, np.ones(2))


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize("split", [False, True])
def test_transfer_and_restart_reunite_each_parent(tmp_path, backend, split):
    """A real transfer can place both fragments of an origin in one parcel."""
    data = _network()
    if split:
        _HALF.apply(data, 1.0)
    session = StatisticalParticleTransport.from_populations(
        data, data, boxes=(1, 0)
    )
    driver = _on_backend(session, backend)
    driver.exchange(1, 0.25)
    session = _read_session(driver)
    path = tmp_path / "transport.npz"
    save_statistical_transport(path, session)
    for current in (session, load_statistical_transport(path)):
        detached = _detach(current, (1, 0))
        if split:
            _check_rates(detached, np.array([0.75, 1.25]))
        _HALF.apply(detached, 1.0)
        _check_rates(detached, np.ones(2))


def test_independent_networks_keep_equal_local_ids_distinct(tmp_path):
    """Identical independent inputs contribute four distinct half-members."""
    first, second = _network(), _network()
    for source in (first, second):
        _HALF.apply(source, 1.0)
    session = StatisticalParticleTransport.from_populations(
        first, second, boxes=(0, 1)
    )
    path = tmp_path / "independent.npz"
    save_statistical_transport(path, session)
    detached = _detach(load_statistical_transport(path), (0, 1))
    _HALF.apply(detached, 1.0)
    # Four independent half-members give six unordered pairs of weight 1/4.
    assert_allclose(
        _process().rate(_build_test_aerosol(detached)),
        -1.5 / detached.volume**2,
        rtol=2e-14,
        atol=0,
    )


def test_reunion_preserves_distinct_flanks_and_charge():
    """Two differently grown members of origin 73 form one collision pair."""
    boxes = tuple(
        _make_flank_population(dry=dry, water=water).boxes[0]
        for dry, water in ((1.0, 0.25), (4.0, 0.5))
    )
    for box in boxes:
        box.packet["exchange_origin"] = np.array([73], dtype=np.int64)
    data = StatisticalParticleData(boxes, ("organic",), np.ones(2), 4, 4)
    session = StatisticalParticleTransport.from_populations(
        data, data, boxes=(0, 1)
    )
    session.exchange(0, 1.0)
    result = _detach(session, (0, 1))
    packet = result.boxes[1].packet
    assert_array_equal(packet["exchange_origin"], [73])
    assert_array_equal(packet["edge_group"], [0, 0])
    assert_array_equal(
        packet["node_mass"],
        np.concatenate([b.packet["node_mass"] for b in boxes]),
    )
    assert_array_equal(result.population.sum(1), [0, 2])
    assert_array_equal(result.charge_inventory, [0, 4])
    for field in ("species_mass_inventory", "water_mass_inventory"):
        assert_allclose(
            getattr(result, field).sum(0),
            getattr(data, field).sum(0),
            rtol=2e-15,
            atol=0,
        )
    assert_allclose(
        _process().rate(_build_test_aerosol(result)),
        [0.0, -1.0],
        rtol=2e-14,
        atol=0,
    )


def test_single_box_detachment_preserves_owned_origins():
    """An independent copy of one parcel retains its original network IDs."""
    data = _network()
    _HALF.apply(data, 1.0)
    session = StatisticalParticleTransport.from_populations(data, boxes=(1,))
    original = data.boxes[1].packet["exchange_origin"]
    detached = session.to_statistical_particles(0).boxes[0]
    assert_array_equal(
        np.sort(detached.packet["exchange_origin"]), np.sort(original)
    )
    detached.packet["exchange_origin"][:] = 72
    again = session.to_statistical_particles(0).boxes[0]
    assert_array_equal(np.sort(again.packet["exchange_origin"]), [0, 1])
    assert_array_equal(np.sort(original), [0, 1])


def test_checkpoint_rejects_overlapping_origin_range(tmp_path):
    """Fresh origins must start above every ID in the restored network."""
    data = _network()
    _HALF.apply(data, 1.0)
    session = StatisticalParticleTransport.from_populations(
        data, data, boxes=(0, 1)
    )
    path = tmp_path / "shared.npz"
    save_statistical_transport(path, session)
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    header = json.loads(fields["header"].item())
    header["shared_origin_start"] = 1
    np.savez(path, **{**fields, "header": json.dumps(header)})
    with pytest.raises(ValueError, match="shared transport origins"):
        load_statistical_transport(path)


def test_new_origins_reserve_unselected_boxes(tmp_path):
    """Fresh groups must not reuse a live ID elsewhere in the network."""
    source = _network()
    extra = _network()
    _HALF.apply(extra, 1.0)
    extra.boxes[0].packet["exchange_origin"][:] = [0, 73]
    data = StatisticalParticleData(
        (*source.boxes, extra.boxes[0]),
        source.species,
        np.array([0.8, 1.6, 0.8]),
        4,
        4,
        (10, 3, 21),
    )
    session = StatisticalParticleTransport.from_populations(
        data, data, boxes=(1, 0)
    )
    path = tmp_path / "subset.npz"
    save_statistical_transport(path, session)
    result = _detach(load_statistical_transport(path), (1, 0))
    # Fresh origins are assigned in physical box ID order.
    assert_array_equal(result.boxes[0].packet["exchange_origin"], [75])
    assert_array_equal(result.boxes[1].packet["exchange_origin"], [74])
    assert all("exchange_origin" not in box.packet for box in source.boxes)
