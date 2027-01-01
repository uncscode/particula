"""Tests for F02 unified fixed-capacity resident GPU statistical layout."""

import numpy as np
import pytest
import warp as wp

from particula.execution.preparation_context import BuiltinPreparationContext
from particula.gpu import (
    from_warp_statistical_particles,
    to_warp_statistical_particles,
)
from particula.gpu.statistical_particles import WarpStatisticalParticleData
from particula.gpu.statistical_transport import (
    WarpStatisticalParticleTransport,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleBox,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)
from particula.particles.statistical_archive import _pack_statistical_state

DEVICES = ["cpu", "cuda:0"]


def _skip_if_no_cuda(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("requires physical CUDA")


def _make_mixed_occupancy_population() -> StatisticalParticleData:
    """Create 3 boxes: empty, partially filled v4, and full-buffer v3."""
    # Box 0: empty box (0 live rows)
    empty_resolved = ParticleData(
        masses=np.zeros((1, 0, 3)),
        population=np.zeros((1, 0)),
        charge=np.zeros((1, 0)),
        density=np.array([1400.0, 1770.0, 1000.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    box_empty = StatisticalParticleData.from_resolved(
        empty_resolved,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=2,
        buffer_capacity=2,
    ).boxes[0]

    # Box 1: partially filled v4 shape (1 core row out of capacity=2, 2 free buffer slots)
    v4_packet = _get_shape_packet(
        np.array([0, 1]),
        np.array([1400.0, 1770.0]),
        np.array([0]),
        np.array([2]),
        np.array([0]),
        np.array([[[1.0, 0.5, 0.2], [2.0, 1.0, 0.4]]]) * 1e-18,
        np.array([[1 / 3, 2 / 3]]),
        np.array([10]),
    )
    box_partial = StatisticalParticleBox.from_packet(
        v4_packet, weight=np.array([3.5])
    )
    box_partial.clock = 4.25
    box_partial.rng[:] = [99, 7]

    # Box 2: full core + full buffer (2 core rows + 2 buffer rows with roles 1 and 3)
    full_resolved = ParticleData(
        masses=np.array(
            [
                [
                    [1.0e-18, 0.2e-18, 0.1e-18],
                    [2.0e-18, 0.4e-18, 0.2e-18],
                    [3.0e-18, 0.6e-18, 0.3e-18],
                    [4.0e-18, 0.8e-18, 0.4e-18],
                ]
            ]
        ),
        population=np.array([[1.0, 2.0, 3.0, 4.0]]),
        charge=np.array([[0.0, 1.0, -1.0, 2.0]]),
        density=np.array([1400.0, 1770.0, 1000.0]),
        volume=np.array([2.0]),
        distribution_type="particle_resolved",
    )
    box_full = StatisticalParticleData.from_resolved(
        full_resolved,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=4,
        buffer_capacity=0,
    ).boxes[0]
    box_full.role = np.array([0, 0, 1, 3], dtype=np.uint8)
    box_full.row_ids = np.array([10, 20, 30, 40], dtype=np.int64)

    return StatisticalParticleData(
        boxes=(box_empty, box_partial, box_full),
        species=("organic", "sulfate"),
        volume=np.array([1.0, 1.5, 2.0]),
        capacity=2,
        buffer_capacity=2,
        box_ids=(100, 200, 300),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_resident_round_trip_empty_partial_and_full_buffer_bit_for_bit(device):
    """Upload/download preserves exact bits and zero host/device aliasing."""
    _skip_if_no_cuda(device)
    population = _make_mixed_occupancy_population()
    original_header, original_arrays = _pack_statistical_state(population)
    snapshot_copies = {k: v.copy() for k, v in original_arrays.items()}

    resident = to_warp_statistical_particles(population, device=device)
    assert isinstance(resident, WarpStatisticalParticleData)
    assert resident.device == device
    assert resident.n_boxes == 3
    assert resident.n_species == 2
    assert resident.capacity == 2
    assert resident.buffer_capacity == 2
    assert resident.row_capacity == 4

    # Mutate original host population after upload to prove no aliasing.
    population.volume[0] = 999.0
    population.boxes[1].weight[0] = 1234.0

    restored = from_warp_statistical_particles(resident)
    restored_header, restored_arrays = _pack_statistical_state(restored)
    assert restored_header == original_header
    for key, expected in snapshot_copies.items():
        np.testing.assert_array_equal(restored_arrays[key], expected)

    # Mutating restored CPU arrays does not mutate the resident device copy.
    restored.volume[1] = 888.0
    restored_again = from_warp_statistical_particles(resident)
    assert restored_again.volume[1] == 1.5


@pytest.mark.parametrize("device", DEVICES)
def test_resident_inventory_reduction_and_in_place_buffer_activation(device):
    """On-device inventory matches CPU and buffer activation never reallocates."""
    _skip_if_no_cuda(device)
    population = _make_mixed_occupancy_population()
    carrier = to_warp_statistical_particles(
        population, device=device, subgroup_capacity=8
    )

    reduced = carrier.reduce_inventory()
    np.testing.assert_allclose(
        reduced["number"], population.population.sum(1), rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        reduced["water"], population.water_mass_inventory, rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        reduced["charge"], population.charge_inventory, rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        reduced["species_mass"],
        population.species_mass_inventory,
        rtol=1e-14,
        atol=0,
    )

    # Record exact device pointers of every resident buffer before activation.
    state = carrier.resident
    ptrs_before = {
        name: getattr(state, name).ptr
        for name in (
            "row_occupied",
            "row_weight",
            "row_role",
            "row_ids",
            "row_total_dry",
            "row_water",
            "row_dry_species",
            "subgroup_occupied",
            "subgroup_row",
            "subgroup_count",
            "subgroup_charge",
            "subgroup_diameter",
            "subgroup_water",
            "subgroup_dry_species",
            "active_rows",
            "active_subgroups",
            "scratch_status",
            "scratch_inventory",
        )
    }

    # Activate an inactive buffer slot (role 1 = daughter) in box 1 at slot 2.
    added_dry = np.array([5.0e-18, 2.5e-18])
    carrier.activate_buffer_slot(
        box=1,
        row_slot=2,
        subgroup_slot=3,
        row_id=77,
        role=1,
        weight=2.0,
        count=1.5,
        charge=-2,
        diameter=1.2e-7,
        water=0.75e-18,
        dry_species=added_dry,
    )

    # Verify zero buffer reallocations (every device pointer is unchanged).
    for name, before_ptr in ptrs_before.items():
        assert getattr(state, name).ptr == before_ptr

    updated = carrier.reduce_inventory()
    # Number and charge include subgroup count. Water and dry mass
    # already include it and scale only by row weight. Check every box
    # against the pre-activation inventory, including the empty neighbor.
    for field, addition in (
        ("number", 2.0 * 1.5),
        ("water", 2.0 * 0.75e-18),
        ("charge", 2.0 * 1.5 * (-2)),
        ("species_mass", 2.0 * added_dry),
    ):
        expected = reduced[field].copy()
        expected[1] += addition
        np.testing.assert_allclose(updated[field], expected, rtol=1e-14, atol=0)

    # Attempting to activate an already-occupied slot raises ValueError cleanly.
    with pytest.raises(ValueError, match="occupied or out-of-range"):
        carrier.activate_buffer_slot(
            box=1,
            row_slot=2,
            subgroup_slot=4,
            row_id=78,
            role=2,
            weight=1.0,
            count=1.0,
            charge=0,
            diameter=1e-7,
            water=0.0,
            dry_species=added_dry,
        )

    # Downloading after resident mutation restores the activated buffer slot
    # and matches on-device reduce_inventory() exactly.
    downloaded = from_warp_statistical_particles(carrier)
    downloaded.validate_representation()
    # Keep the original flank budget and round only the new slot's count.
    np.testing.assert_array_equal(downloaded.boxes[1].packet["draws"], [10, 2])
    np.testing.assert_allclose(
        downloaded.population.sum(1), updated["number"], rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        downloaded.water_mass_inventory, updated["water"], rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        downloaded.charge_inventory, updated["charge"], rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        downloaded.species_mass_inventory,
        updated["species_mass"],
        rtol=1e-14,
        atol=0,
    )
    assert 77 in downloaded.boxes[1].row_ids
    assert 1 in downloaded.boxes[1].role

    # Out-of-range box indices fail cleanly before any device status write.
    for bad_box in (-1, carrier.n_boxes, True):
        with pytest.raises(ValueError, match="out of range"):
            carrier.activate_buffer_slot(
                box=bad_box,  # type: ignore[arg-type]
                row_slot=3,
                subgroup_slot=5,
                row_id=79,
                role=1,
                weight=1.0,
                count=1.0,
                charge=0,
                diameter=1e-7,
                water=0.0,
                dry_species=added_dry,
            )


@pytest.mark.parametrize("device", DEVICES)
def test_buffer_activation_preserves_cloud_controller_per_box(device):
    """Only the fresh fit initializes at the current cloud target."""
    _skip_if_no_cuda(device)
    dry = np.geomspace(1e-19, 1e-17, 40)
    resolved = ParticleData(
        masses=np.column_stack((dry, np.full(40, 2e-14)))[None, :, :],
        population=np.full((1, 40), 1e5),
        density=np.array([1500.0, 1000.0]),
        charge=np.zeros((1, 40)),
        volume=np.ones(1),
        distribution_type="particle_resolved",
    )
    fresh = StatisticalParticleData.from_resolved(
        resolved,
        species=("dry",),
        water_index=1,
        capacity=16,
        buffer_capacity=2,
    )
    session = StatisticalParticleTransport.from_populations(fresh)
    session.regroup(0, target=0.0)
    saved = session.to_statistical_particles(0).boxes[0]
    saved.clock = 4.25
    saved.rng[:] = [99, 7]
    population = StatisticalParticleData(
        (fresh.boxes[0], saved), fresh.species, np.ones(2), 16, 2
    )
    carrier = to_warp_statistical_particles(
        population, device=device, subgroup_capacity=len(dry) + 1
    )

    def check(added):
        restored = from_warp_statistical_particles(carrier)
        np.testing.assert_array_equal(
            restored.number_density, 4_000_000 + added
        )
        np.testing.assert_array_equal(restored.charge_inventory, -added)
        np.testing.assert_allclose(
            restored.water_mass_inventory, 8e-8, rtol=1e-14, atol=0
        )
        np.testing.assert_allclose(
            restored.species_mass_inventory[:, 0],
            dry.sum() * 1e5 + added * 1e-20,
            rtol=1e-14,
            atol=0,
        )
        for box, original in zip(restored.boxes, population.boxes, strict=True):
            assert box.clock == original.clock
            np.testing.assert_array_equal(box.rng, original.rng)
            np.testing.assert_array_equal(box.allocation, original.allocation)

        # Even with one dry addition, the cloud fraction exceeds 0.08.
        resumed = StatisticalParticleTransport.from_populations(
            restored, restored, boxes=(0, 1)
        )
        initial = resumed.regroup(0, threshold=1.0)
        assert initial.gap == initial.requested == initial.moved == 0
        assert resumed.to_statistical_particles(0).boxes[0].allocation[0] == 1
        result = resumed.regroup(1, threshold=1.0)
        assert result.gap == 40 * (1 - 0.75)
        # Nine quarter steps bring the gap below one point. The 16 core
        # rows warrant two requests, but only an extra row needs merging.
        applied = 1 - 0.25 * 0.75**9
        assert result.remaining_gap == 40 * (1 - applied)
        assert result.requested == 2
        assert result.moved == added[1]
        assert (
            resumed.to_statistical_particles(1).boxes[0].allocation[0]
            == applied
        )

    added = np.zeros(2)
    check(added)
    for index, box in enumerate(population.boxes):
        carrier.activate_buffer_slot(
            index,
            row_slot=len(box.weight),
            subgroup_slot=len(box.packet["count"]),
            row_id=9999,
            role=2,
            weight=1.0,
            count=1.0,
            charge=-1,
            diameter=(6e-20 / (1500 * np.pi)) ** (1 / 3),
            water=0.0,
            dry_species=np.array([1e-20]),
        )
        added[index] = 1
        check(added)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("overflow", [False, True])
def test_mutated_box_sums_existing_flank_budgets(device, overflow):
    """Keep the exact draw budget even when one point cannot store it."""
    _skip_if_no_cuda(device)
    packet = _get_shape_packet(
        np.array([7]),
        np.array([1500.0]),
        np.array([0]),
        np.array([1]),
        np.array([0, 0]),
        np.array([[[1, 0], [2, 0]], [[2, 0], [3, 0]]]) * 1e-21,
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([2**63, 2**63], dtype=np.uint64)
        if overflow
        else np.array([2**62, 2**62 + 1], dtype=np.int64),
    )
    box = StatisticalParticleBox.from_packet(packet, weight=[1.0])
    data = StatisticalParticleData((box,), ("org",), np.array([1.0]), 1, 2)
    carrier = to_warp_statistical_particles(data, device=device)
    for slot, count in enumerate((1.0, float(2**63)), start=1):
        carrier.activate_buffer_slot(
            0,
            row_slot=slot,
            subgroup_slot=slot,
            row_id=slot + 10,
            role=1,
            weight=1.0,
            count=count,
            charge=0,
            diameter=1e-8,
            water=0.0,
            dry_species=np.array([1e-21 * count]),
        )
        if slot == 1:
            restored = from_warp_statistical_particles(carrier).boxes[0]
            expected = [2**63, 2**63, 1] if overflow else [2**63 + 1, 1]
            np.testing.assert_array_equal(
                restored.packet["draws"], np.array(expected, dtype=np.uint64)
            )
            np.testing.assert_array_equal(restored.packet["count"], [6, 1])
            if overflow:
                for field in (
                    "node_mass",
                    "node_count",
                    "edge_group",
                    "resolution",
                ):
                    np.testing.assert_array_equal(
                        restored.packet[field][:-1], packet[field]
                    )
                # A changed count must prevent recovery from stale flanks.
                counts = carrier.resident.subgroup_count
                live = counts.numpy().copy()
                live[0, 0] += 1
                counts.assign(live)
                with pytest.raises(OverflowError, match="draw budget"):
                    from_warp_statistical_particles(carrier)
                live[0, 0] -= 1
                counts.assign(live)
        else:
            # The unsigned sum must not hide an invalid signed cast for
            # an activated slot with no existing budget.
            with pytest.raises(
                ValueError, match="inferred diagnostic draw budget"
            ):
                from_warp_statistical_particles(carrier)


@pytest.mark.parametrize("device", DEVICES)
def test_activate_buffer_slot_enforces_buffer_role_capacity(device):
    """Unused core capacity cannot be consumed as buffer rows when buffer_capacity=0."""
    _skip_if_no_cuda(device)
    pop = _make_mixed_occupancy_population()
    # capacity=2, buffer_capacity=0, 1 live core row -> 1 free core slot, 0 buffer capacity.
    no_buffer = StatisticalParticleData(
        (pop.boxes[1],),
        pop.species,
        np.array([1.5]),
        capacity=2,
        buffer_capacity=0,
    )
    carrier = to_warp_statistical_particles(
        no_buffer, device=device, subgroup_capacity=4
    )
    with pytest.raises(ValueError, match="buffer row capacity exhausted"):
        carrier.activate_buffer_slot(
            box=0,
            row_slot=1,
            subgroup_slot=2,
            row_id=99,
            role=1,
            weight=1.0,
            count=1.0,
            charge=0,
            diameter=1e-7,
            water=0.1e-18,
            dry_species=np.array([1e-18, 1e-18]),
        )
    # State remains completely unchanged after rejected activation.
    restored = from_warp_statistical_particles(carrier)
    assert len(restored.boxes[0].weight) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_transport_reuses_fixed_staging_buffers_without_reallocation(device):
    """WarpStatisticalParticleTransport steps without reallocating device buffers."""
    _skip_if_no_cuda(device)
    pop = _make_mixed_occupancy_population()
    box_a = StatisticalParticleData(
        (pop.boxes[1],), pop.species, np.array([1.5]), 4, 4
    )
    box_b = StatisticalParticleData(
        (pop.boxes[2],), pop.species, np.array([2.0]), 4, 4
    )
    cpu_session = StatisticalParticleTransport.from_populations(box_a, box_b)
    gpu_session = WarpStatisticalParticleTransport(cpu_session, device=device)

    weight_ptrs = {gpu_session._weights.ptr, gpu_session._staged_weights.ptr}
    start_ptrs = {gpu_session._starts.ptr, gpu_session._staged_starts.ptr}
    status_ptr = gpu_session._status.ptr

    # The partial row has weight 3.5 and mean node scale
    # 1/3 * 1 + 2/3 * 2. The full parcel has multiplicities 1..4
    # multiplying masses proportional to 1..4, hence sum(i**2) = 30.
    # Columns are number, elementary charges, water, organic and sulfate
    # (all masses in kg per parcel, independent of represented volume).
    a = np.array([3.5, 7, 7 / 6 * 1e-18, 35 / 6 * 1e-18, 35 / 12 * 1e-18])
    b = np.array([10, 7, 3e-18, 30e-18, 6e-18])

    def check_parcels(left, right):
        for index, expected in enumerate((left, right)):
            carrier = gpu_session.to_resident_particles(index)
            inventory = carrier.reduce_inventory()
            actual = [
                inventory["number"][0],
                inventory["charge"][0],
                inventory["water"][0],
                *inventory["species_mass"][0],
            ]
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)

    gpu_session.exchange(0, 0.25)
    check_parcels(0.75 * a, b + 0.25 * a)
    gpu_session.regroup(1, target=0.5, threshold=5.0)
    check_parcels(0.75 * a, b + 0.25 * a)
    gpu_session.exchange(1, 0.1)
    check_parcels(0.775 * a + 0.1 * b, 0.9 * b + 0.225 * a)

    assert {
        gpu_session._weights.ptr,
        gpu_session._staged_weights.ptr,
    } == weight_ptrs
    assert {
        gpu_session._starts.ptr,
        gpu_session._staged_starts.ptr,
    } == start_ptrs
    assert gpu_session._status.ptr == status_ptr

    exported = gpu_session.to_resident_particles(1)
    assert exported.device == device
    assert exported.n_boxes == 1


@pytest.mark.parametrize("device", DEVICES)
def test_preparation_context_binds_resident_statistical_particles_directly(
    device,
):
    """BuiltinPreparationContext binds resident statistical state without resolved expansion."""
    _skip_if_no_cuda(device)
    population = _make_mixed_occupancy_population()
    resident = to_warp_statistical_particles(population, device=device)
    context = BuiltinPreparationContext(
        wp=wp,
        session=None,  # type: ignore[arg-type]
        registry=None,  # type: ignore[arg-type]
        device=None,  # type: ignore[arg-type]
        time_step=1.0,
        failure=None,
        plans=(),
        fields=None,  # type: ignore[arg-type]
        bindings={},
        auxiliary={},
        observers=[],
        statistical_particles=resident,
    )
    assert context.has_resident_statistical_particles is True
    assert context.statistical_particles is resident
    assert context.statistical_layout is None
