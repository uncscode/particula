"""Fixed-capacity resident statistical storage on Warp CPU and CUDA."""

# mypy: disable-error-code="valid-type, operator"

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import warp as wp

from particula.gpu.conversion import _validate_device
from particula.particles._statistical import packet_ops
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
    _sum_draw_budgets,
)
from particula.particles.statistical_archive import (
    _pack_statistical_state,
    _unpack_statistical_state,
)
from particula.particles.statistical_exchange import _get_rebuilt_origins
from particula.particles.statistical_particle_data import (
    StatisticalParticleBox,
    StatisticalParticleData,
)


@wp.struct
class WarpStatisticalResidentState:
    """Fixed-capacity, capture-compatible resident device layout per box batch.

    Core rows occupy indices ``0 .. capacity - 1`` (role 0) and buffer rows
    occupy up to ``buffer_capacity`` additional slots (roles 1-3) within the
    shared ``row_capacity = capacity + buffer_capacity`` axis. Inactive buffer
    slots can be activated in place without reallocating any device array.
    """

    row_occupied: wp.array2d(dtype=wp.int32)
    row_weight: wp.array2d(dtype=wp.float64)
    row_role: wp.array2d(dtype=wp.int32)
    row_ids: wp.array2d(dtype=wp.int64)
    row_total_dry: wp.array2d(dtype=wp.float64)
    row_water: wp.array2d(dtype=wp.float64)
    row_dry_species: wp.array3d(dtype=wp.float64)

    subgroup_occupied: wp.array2d(dtype=wp.int32)
    subgroup_row: wp.array2d(dtype=wp.int32)
    subgroup_count: wp.array2d(dtype=wp.float64)
    subgroup_charge: wp.array2d(dtype=wp.int64)
    subgroup_diameter: wp.array2d(dtype=wp.float64)
    subgroup_water: wp.array2d(dtype=wp.float64)
    subgroup_dry_species: wp.array3d(dtype=wp.float64)

    volume: wp.array(dtype=wp.float64)
    density: wp.array(dtype=wp.float64)
    registry: wp.array(dtype=wp.int64)
    clock: wp.array(dtype=wp.float64)
    allocation: wp.array2d(dtype=wp.float64)
    rng: wp.array2d(dtype=wp.uint64)
    active_rows: wp.array(dtype=wp.int32)
    active_subgroups: wp.array(dtype=wp.int32)
    box_mutated: wp.array(dtype=wp.int32)

    scratch_status: wp.array(dtype=wp.int32)
    scratch_inventory: wp.array2d(dtype=wp.float64)

    n_boxes: wp.int32
    n_species: wp.int32
    capacity: wp.int32
    buffer_capacity: wp.int32
    row_capacity: wp.int32
    subgroup_capacity: wp.int32


@wp.kernel
def _reduce_resident_inventory_kernel(
    state: WarpStatisticalResidentState,
):
    """Reduce extensive count, water, charge and dry species mass per box."""
    box = wp.tid()
    number = wp.float64(0.0)
    water = wp.float64(0.0)
    charge = wp.float64(0.0)
    for g in range(state.subgroup_capacity):
        if state.subgroup_occupied[box, g] != 0:
            row = state.subgroup_row[box, g]
            if row >= 0 and row < state.row_capacity:
                if state.row_occupied[box, row] != 0:
                    w = state.row_weight[box, row]
                    cnt = state.subgroup_count[box, g]
                    number = number + w * cnt
                    water = water + w * state.subgroup_water[box, g]
                    charge = charge + w * cnt * wp.float64(
                        state.subgroup_charge[box, g]
                    )
    state.scratch_inventory[box, 0] = number
    state.scratch_inventory[box, 1] = water
    state.scratch_inventory[box, 2] = charge
    for s in range(state.n_species):
        species_mass = wp.float64(0.0)
        for r in range(state.row_capacity):
            if state.row_occupied[box, r] != 0:
                species_mass = species_mass + (
                    state.row_weight[box, r] * state.row_dry_species[box, r, s]
                )
        state.scratch_inventory[box, 3 + s] = species_mass


@wp.kernel
def _activate_buffer_slot_kernel(
    state: WarpStatisticalResidentState,
    box: wp.int32,
    row_slot: wp.int32,
    subgroup_slot: wp.int32,
    row_id: wp.int64,
    role: wp.int32,
    weight: wp.float64,
    count: wp.float64,
    charge: wp.int64,
    diameter: wp.float64,
    water: wp.float64,
    dry_species: wp.array(dtype=wp.float64),
):
    """Activate a free buffer row and subgroup in place without reallocation."""
    if box < 0 or box >= state.n_boxes:
        return
    if (
        row_slot < 0
        or row_slot >= state.row_capacity
        or subgroup_slot < 0
        or subgroup_slot >= state.subgroup_capacity
        or state.row_occupied[box, row_slot] != 0
        or state.subgroup_occupied[box, subgroup_slot] != 0
    ):
        state.scratch_status[box] = wp.int32(-1)
        return
    occupied_buffer = wp.int32(0)
    duplicate_id = wp.int32(0)
    for r in range(state.row_capacity):
        if state.row_occupied[box, r] != 0:
            if state.row_role[box, r] != 0:
                occupied_buffer = occupied_buffer + wp.int32(1)
            if state.row_ids[box, r] == row_id:
                duplicate_id = wp.int32(1)
    if occupied_buffer >= state.buffer_capacity:
        state.scratch_status[box] = wp.int32(-2)
        return
    if duplicate_id != 0:
        state.scratch_status[box] = wp.int32(-3)
        return
    total_dry = wp.float64(0.0)
    for s in range(state.n_species):
        m = dry_species[s]
        state.row_dry_species[box, row_slot, s] = m
        state.subgroup_dry_species[box, subgroup_slot, s] = m
        total_dry = total_dry + m
    state.row_occupied[box, row_slot] = wp.int32(1)
    state.row_weight[box, row_slot] = weight
    state.row_role[box, row_slot] = role
    state.row_ids[box, row_slot] = row_id
    state.row_total_dry[box, row_slot] = total_dry
    state.row_water[box, row_slot] = water

    state.subgroup_occupied[box, subgroup_slot] = wp.int32(1)
    state.subgroup_row[box, subgroup_slot] = row_slot
    state.subgroup_count[box, subgroup_slot] = count
    state.subgroup_charge[box, subgroup_slot] = charge
    state.subgroup_diameter[box, subgroup_slot] = diameter
    state.subgroup_water[box, subgroup_slot] = water

    state.active_rows[box] = state.active_rows[box] + wp.int32(1)
    state.active_subgroups[box] = state.active_subgroups[box] + wp.int32(1)
    state.box_mutated[box] = wp.int32(1)
    state.scratch_status[box] = wp.int32(0)


@dataclass(frozen=True)
class WarpStatisticalParticleData:
    """Unified fixed-capacity resident GPU carrier for statistical particles.

    Owns the fixed-capacity ``resident`` Warp struct (for capture-safe stepping
    without host dict flattening or buffer reallocation) alongside detached
    archive fields for bit-for-bit CPU round-trip restoration.

    Attributes:
        header: CPU archive metadata, including box IDs and dry species order.
        arrays: Owned, flat Warp arrays keyed by archive field name.
        shapes: Original NumPy shapes, including scalars and empty axes.
        device: Canonical Warp device name on which the arrays reside.
        resident: Fixed-capacity ``WarpStatisticalResidentState`` struct.
    """

    header: dict
    arrays: dict
    shapes: dict
    device: str
    resident: WarpStatisticalResidentState

    @property
    def n_boxes(self) -> int:
        """Number of physical boxes in this resident batch."""
        return int(self.resident.n_boxes)

    @property
    def n_species(self) -> int:
        """Number of dry particle species."""
        return int(self.resident.n_species)

    @property
    def capacity(self) -> int:
        """Core row capacity per box."""
        return int(self.resident.capacity)

    @property
    def buffer_capacity(self) -> int:
        """Buffer row capacity per box (roles 1-3)."""
        return int(self.resident.buffer_capacity)

    @property
    def row_capacity(self) -> int:
        """Total fixed row capacity (core + buffer) per box."""
        return int(self.resident.row_capacity)

    @property
    def subgroup_capacity(self) -> int:
        """Fixed subgroup slot capacity per box."""
        return int(self.resident.subgroup_capacity)

    def reduce_inventory(self) -> dict[str, np.ndarray]:
        """Reduce extensive inventories on device into bounded scratch.

        Returns:
            Detached NumPy dictionary with ``number``, ``water``, ``charge``
            and ``species_mass`` arrays in box order.
        """
        wp.launch(
            _reduce_resident_inventory_kernel,
            dim=self.n_boxes,
            inputs=[self.resident],
            device=self.device,
        )
        host = self.resident.scratch_inventory.numpy().copy()
        return {
            "number": host[:, 0].copy(),
            "water": host[:, 1].copy(),
            "charge": host[:, 2].copy(),
            "species_mass": host[:, 3:].copy(),
        }

    def activate_buffer_slot(
        self,
        box: int,
        *,
        row_slot: int,
        subgroup_slot: int,
        row_id: int,
        role: int,
        weight: float,
        count: float,
        charge: int,
        diameter: float,
        water: float,
        dry_species: np.ndarray,
    ) -> None:
        """Activate an inactive buffer slot in place without reallocation.

        Args:
            box: Positional box index.
            row_slot: Free slot index in ``0 .. row_capacity - 1``.
            subgroup_slot: Free subgroup slot in ``0 .. subgroup_capacity - 1``.
            row_id: Nonnegative row identifier.
            role: Buffer role code in ``1..3``.
            weight: Positive physical source multiplicity.
            count: Positive unit-weight subgroup count.
            charge: Signed elementary charge per member.
            diameter: Representative dry diameter in metres.
            water: Unit-weight liquid water mass (kg).
            dry_species: Unit-weight dry species masses (kg), shape ``(S,)``.

        Raises:
            ValueError: Slot indices, role or device occupancy check failed.
        """
        if (
            isinstance(box, bool)
            or not isinstance(box, Integral)
            or not 0 <= int(box) < self.n_boxes
        ):
            raise ValueError(
                f"box index {box} out of range for {self.n_boxes} boxes"
            )
        box_idx = int(box)
        if role not in (1, 2, 3):
            raise ValueError("buffer slot role must be 1, 2, or 3")
        if (
            isinstance(row_id, bool)
            or not isinstance(row_id, Integral)
            or int(row_id) < 0
        ):
            raise ValueError("row_id must be a nonnegative integer")
        species_arr = np.ascontiguousarray(dry_species, dtype=np.float64)
        if (
            species_arr.shape != (self.n_species,)
            or not np.isfinite(species_arr).all()
            or np.any(species_arr < 0)
        ):
            raise ValueError(
                "dry_species must be finite nonnegative with shape (n_species,)"
            )
        with np.errstate(over="ignore", under="ignore"):
            physical_count = float(weight) * float(count)
        if (
            not np.isfinite([weight, count, water, diameter]).all()
            or weight < packet_ops.MIN_POSITIVE_COUNT
            or count < packet_ops.MIN_POSITIVE_COUNT
            or not np.isfinite(physical_count)
            or physical_count < packet_ops.MIN_POSITIVE_COUNT
            or water < 0
            or diameter < 0
            or float(species_arr.sum()) + float(water) <= 0
        ):
            raise ValueError(
                "invalid physical weight, count, mass or diameter for buffer "
                "slot"
            )
        dev_species: Any = wp.array(species_arr, device=self.device, copy=True)
        wp.launch(
            _activate_buffer_slot_kernel,
            dim=1,
            inputs=[
                self.resident,
                wp.int32(box_idx),
                wp.int32(row_slot),
                wp.int32(subgroup_slot),
                wp.int64(row_id),
                wp.int32(role),
                wp.float64(weight),
                wp.float64(count),
                wp.int64(charge),
                wp.float64(diameter),
                wp.float64(water),
                dev_species,
            ],
            device=self.device,
        )
        status = int(self.resident.scratch_status.numpy()[box_idx])
        if status == -1:
            raise ValueError(
                "cannot activate occupied or out-of-range buffer slot"
            )
        if status == -2:
            raise ValueError("buffer row capacity exhausted")
        if status == -3:
            raise ValueError(f"duplicate row_id {row_id} in box {box_idx}")


def _build_resident_state(
    data,
    *,
    device: str,
    subgroup_capacity: int | None = None,
) -> WarpStatisticalResidentState:
    """Pack a validated CPU population into fixed-capacity resident buffers."""
    n_boxes = data.n_boxes
    n_species = data.n_species
    capacity = int(data.capacity)
    buffer_capacity = int(data.buffer_capacity)
    row_capacity = capacity + buffer_capacity
    max_live_subgroups = max(
        (len(box.packet["count"]) for box in data.boxes), default=0
    )
    default_subgroups = max(1, max_live_subgroups, row_capacity)
    if subgroup_capacity is None:
        g_cap = default_subgroups
    else:
        g_cap = int(subgroup_capacity)
        if g_cap < max(1, max_live_subgroups):
            raise ValueError(
                "subgroup_capacity is smaller than occupied box subgroups"
            )

    row_occupied = np.zeros((n_boxes, row_capacity), dtype=np.int32)
    row_weight = np.zeros((n_boxes, row_capacity), dtype=np.float64)
    row_role = np.zeros((n_boxes, row_capacity), dtype=np.int32)
    row_ids = np.full((n_boxes, row_capacity), -1, dtype=np.int64)
    row_total_dry = np.zeros((n_boxes, row_capacity), dtype=np.float64)
    row_water = np.zeros((n_boxes, row_capacity), dtype=np.float64)
    row_dry_species = np.zeros(
        (n_boxes, row_capacity, n_species), dtype=np.float64
    )

    subgroup_occupied = np.zeros((n_boxes, g_cap), dtype=np.int32)
    subgroup_row = np.full((n_boxes, g_cap), -1, dtype=np.int32)
    subgroup_count = np.zeros((n_boxes, g_cap), dtype=np.float64)
    subgroup_charge = np.zeros((n_boxes, g_cap), dtype=np.int64)
    subgroup_diameter = np.zeros((n_boxes, g_cap), dtype=np.float64)
    subgroup_water = np.zeros((n_boxes, g_cap), dtype=np.float64)
    subgroup_dry_species = np.zeros(
        (n_boxes, g_cap, n_species), dtype=np.float64
    )

    clock = np.zeros(n_boxes, dtype=np.float64)
    allocation = np.zeros((n_boxes, 2), dtype=np.float64)
    rng = np.zeros((n_boxes, 2), dtype=np.uint64)
    active_rows = np.zeros(n_boxes, dtype=np.int32)
    active_subgroups = np.zeros(n_boxes, dtype=np.int32)

    for b, box in enumerate(data.boxes):
        pkt = box.packet
        r_len = len(box.weight)
        g_len = len(pkt["count"])
        active_rows[b] = r_len
        active_subgroups[b] = g_len
        clock[b] = box.clock
        allocation[b] = box.allocation
        rng[b] = box.rng
        if r_len:
            row_occupied[b, :r_len] = 1
            row_weight[b, :r_len] = box.weight
            row_role[b, :r_len] = box.role.astype(np.int32)
            row_ids[b, :r_len] = box.row_ids
            row_total_dry[b, :r_len] = pkt["total"]
            row_water[b, :r_len] = pkt["water"]
            unit_row_dry = packet_ops.get_row_dry_inventory(
                pkt, np.ones(r_len, dtype=np.float64)
            )
            row_dry_species[b, :r_len] = unit_row_dry
        if g_len:
            sg_dry, sg_water = packet_ops.get_subgroup_inventory(pkt)
            subgroup_occupied[b, :g_len] = 1
            subgroup_row[b, :g_len] = pkt["row"].astype(np.int32)
            subgroup_count[b, :g_len] = pkt["count"].astype(np.float64)
            subgroup_charge[b, :g_len] = pkt["charge"].astype(np.int64)
            subgroup_diameter[b, :g_len] = pkt["target"].astype(np.float64)
            subgroup_water[b, :g_len] = sg_water
            subgroup_dry_species[b, :g_len] = sg_dry

    state = WarpStatisticalResidentState()
    state.row_occupied = wp.array(row_occupied, device=device, copy=True)
    state.row_weight = wp.array(row_weight, device=device, copy=True)
    state.row_role = wp.array(row_role, device=device, copy=True)
    state.row_ids = wp.array(row_ids, device=device, copy=True)
    state.row_total_dry = wp.array(row_total_dry, device=device, copy=True)
    state.row_water = wp.array(row_water, device=device, copy=True)
    state.row_dry_species = wp.array(row_dry_species, device=device, copy=True)

    state.subgroup_occupied = wp.array(
        subgroup_occupied, device=device, copy=True
    )
    state.subgroup_row = wp.array(subgroup_row, device=device, copy=True)
    state.subgroup_count = wp.array(subgroup_count, device=device, copy=True)
    state.subgroup_charge = wp.array(subgroup_charge, device=device, copy=True)
    state.subgroup_diameter = wp.array(
        subgroup_diameter, device=device, copy=True
    )
    state.subgroup_water = wp.array(subgroup_water, device=device, copy=True)
    state.subgroup_dry_species = wp.array(
        subgroup_dry_species, device=device, copy=True
    )

    state.volume = wp.array(
        np.ascontiguousarray(data.volume, dtype=np.float64),
        device=device,
        copy=True,
    )
    state.density = wp.array(
        np.ascontiguousarray(data.boxes[0].packet["rho"], dtype=np.float64),
        device=device,
        copy=True,
    )
    state.registry = wp.array(
        np.ascontiguousarray(data.boxes[0].packet["registry"], dtype=np.int64),
        device=device,
        copy=True,
    )
    state.clock = wp.array(clock, device=device, copy=True)
    state.allocation = wp.array(allocation, device=device, copy=True)
    state.rng = wp.array(rng, device=device, copy=True)
    state.active_rows = wp.array(active_rows, device=device, copy=True)
    state.active_subgroups = wp.array(
        active_subgroups, device=device, copy=True
    )
    state.box_mutated = wp.zeros(n_boxes, dtype=wp.int32, device=device)
    state.scratch_status = wp.zeros(n_boxes, dtype=wp.int32, device=device)
    state.scratch_inventory = wp.zeros(
        (n_boxes, n_species + 3), dtype=wp.float64, device=device
    )

    state.n_boxes = wp.int32(n_boxes)
    state.n_species = wp.int32(n_species)
    state.capacity = wp.int32(capacity)
    state.buffer_capacity = wp.int32(buffer_capacity)
    state.row_capacity = wp.int32(row_capacity)
    state.subgroup_capacity = wp.int32(g_cap)
    return state


def to_warp_statistical_particles(
    data,
    *,
    device,
    subgroup_capacity: int | None = None,
) -> WarpStatisticalParticleData:
    """Copy fitted statistical state to a Warp device in fixed-capacity layout.

    Allocates both the fixed-capacity resident ``WarpStatisticalResidentState``
    struct (for capture-safe stepping across core and buffer axes) and detached
    archive fields for bit-for-bit CPU round-trip parity.

    Args:
        data: Validated native CPU statistical population.
        device: Warp device identifier, for example ``cpu`` or ``cuda:0``.
        subgroup_capacity: Optional explicit fixed subgroup capacity per box.

    Returns:
        Owned ``WarpStatisticalParticleData`` with zero host/device aliases.

    Raises:
        ValueError: The source population or subgroup capacity is invalid.
        RuntimeError: Warp cannot resolve the requested device.
    """
    _validate_device(wp, device)
    canonical_device = str(wp.get_device(device))
    header, arrays = _pack_statistical_state(data)
    resident = _build_resident_state(
        data, device=canonical_device, subgroup_capacity=subgroup_capacity
    )
    shapes = {
        field_name: host_array.shape
        for field_name, host_array in arrays.items()
    }
    device_arrays: dict[str, Any] = {
        field_name: wp.array(
            np.ascontiguousarray(host_array).reshape(-1),
            device=canonical_device,
            copy=True,
        )
        for field_name, host_array in arrays.items()
    }
    return WarpStatisticalParticleData(
        header=header,
        arrays=device_arrays,
        shapes=shapes,
        device=canonical_device,
        resident=resident,
    )


def _restore_mutated_box(
    state: WarpStatisticalResidentState,
    box_index: int,
    template: StatisticalParticleData,
    registry: np.ndarray,
    density: np.ndarray,
) -> StatisticalParticleBox:
    """Reconstruct one CPU box directly from live resident device buffers."""
    template_box = template.boxes[box_index]
    row_occ = state.row_occupied.numpy()[box_index] != 0
    row_slots = np.flatnonzero(row_occ)
    row_remap = np.full(len(row_occ), -1, dtype=np.int64)
    row_remap[row_slots] = np.arange(len(row_slots), dtype=np.int64)

    sg_occ = state.subgroup_occupied.numpy()[box_index] != 0
    sg_slots = np.flatnonzero(sg_occ)
    sg_raw_row = state.subgroup_row.numpy()[box_index][sg_slots]
    sg_new_row = row_remap[sg_raw_row]
    order = np.argsort(sg_new_row, kind="stable")
    sg_slots = sg_slots[order]
    sg_new_row = sg_new_row[order]

    sg_count = state.subgroup_count.numpy()[box_index][sg_slots].astype(
        np.float64
    )
    sg_charge = state.subgroup_charge.numpy()[box_index][sg_slots].astype(
        np.int64
    )
    sg_dry = state.subgroup_dry_species.numpy()[box_index][sg_slots].astype(
        np.float64
    )
    sg_water = state.subgroup_water.numpy()[box_index][sg_slots].astype(
        np.float64
    )

    n_groups = len(sg_slots)
    n_materials = len(density) + 1
    node_mass = np.zeros((n_groups, 2, n_materials), dtype=np.float64)
    node_count = np.zeros((n_groups, 2), dtype=np.float64)
    if n_groups:
        per_member = np.column_stack((sg_dry, sg_water)) / sg_count[:, None]
        node_mass[:, 1, :] = per_member
        node_count[:, 1] = sg_count
    source = template_box.packet
    saved = len(source["count"]) if packet_ops.is_shape_packet(source) else 0
    added = sg_slots >= saved
    # Newly activated slots and fitted packets have no flank budgets.
    inferred = np.maximum(1, np.rint(sg_count[added]))
    if np.any(inferred >= 2**63):
        raise ValueError("inferred diagnostic draw budget exceeds int64")
    edge_group = np.arange(n_groups, dtype=np.int64)
    resolution = None
    draws = inferred.astype(np.int64)
    if saved:
        # Diagnostic draws are independent of the row weight. A single
        # daughter can have a relative count above int64.
        try:
            budgets = _sum_draw_budgets(
                source["draws"], source["edge_group"], saved
            )
        except OverflowError:
            # Activation appends slots. Keep the original flanks when their
            # combined budget cannot fit in one point, but never substitute
            # archived geometry for changed resident inventories.
            dry, water = packet_ops.get_subgroup_inventory(source)
            if not (
                np.array_equal(sg_slots[:saved], np.arange(saved))
                and np.array_equal(sg_count[:saved], source["count"])
                and np.array_equal(sg_dry[:saved], dry)
                and np.array_equal(sg_water[:saved], water)
            ):
                raise
            edge_group = np.concatenate(
                (source["edge_group"].astype(np.int64), edge_group[added])
            )
            node_mass = np.concatenate((source["node_mass"], node_mass[added]))
            node_count = np.concatenate(
                (source["node_count"], node_count[added])
            )
            resolution = np.concatenate(
                (
                    source["resolution"],
                    np.ones(len(draws), dtype=source["resolution"].dtype),
                )
            )
            draws = np.concatenate(
                (source["draws"].astype(np.uint64), draws.astype(np.uint64))
            )
        else:
            combined = np.empty(n_groups, dtype=budgets.dtype)
            combined[~added] = budgets[sg_slots[~added]]
            combined[added] = draws
            draws = combined
    packet = _get_shape_packet(
        registry,
        density,
        sg_new_row,
        sg_charge,
        edge_group,
        node_mass,
        node_count,
        draws,
        resolution=resolution,
        controller=bool(source.get("controller", False)),
        exchange_origin=_get_rebuilt_origins(template, box_index, sg_slots),
    )
    return StatisticalParticleBox(
        packet=packet,
        weight=state.row_weight.numpy()[box_index][row_slots].copy(),
        role=state.row_role.numpy()[box_index][row_slots].astype(np.uint8),
        row_ids=state.row_ids.numpy()[box_index][row_slots].copy(),
        window=template_box.window,
        diameter_gain=template_box.diameter_gain,
        allocation=state.allocation.numpy()[box_index].copy(),
        clock=float(state.clock.numpy()[box_index]),
        rng=state.rng.numpy()[box_index].copy(),
    )


def from_warp_statistical_particles(data: WarpStatisticalParticleData):
    """Download statistical state and reconstruct its native CPU representation.

    Unmutated boxes are restored bit-for-bit from detached archive fields; any
    box mutated on device (for example via ``activate_buffer_slot``) is
    reconstructed directly from the live fixed-capacity resident buffers.
    Existing shape subgroups retain their diagnostic draw budgets across
    changes in row weight. If a sum exceeds uint64, the original flanks
    are retained for unchanged inventories.

    Args:
        data: Warp statistical population with resident buffers and metadata.

    Returns:
        Independent CPU statistical population with detached continuation
        arrays.

    Raises:
        ValueError: The reshaped arrays or schema violate the CPU
            representation contract.
        OverflowError: A subgroup's combined diagnostic draw budget exceeds
            uint64 and the live state no longer matches the saved flanks.
    """
    arrays = {
        field_name: device_array.numpy().reshape(data.shapes[field_name]).copy()
        for field_name, device_array in data.arrays.items()
    }
    restored = _unpack_statistical_state(data.header, arrays)
    mutated = data.resident.box_mutated.numpy()
    if not np.any(mutated):
        return restored
    registry = data.resident.registry.numpy().copy()
    density = data.resident.density.numpy().copy()
    volume = data.resident.volume.numpy().copy()
    boxes = tuple(
        _restore_mutated_box(
            data.resident, box_idx, restored, registry, density
        )
        if mutated[box_idx] != 0
        else box
        for box_idx, box in enumerate(restored.boxes)
    )
    return StatisticalParticleData(
        boxes=boxes,
        species=restored.species,
        volume=volume,
        capacity=restored.capacity,
        buffer_capacity=restored.buffer_capacity,
        box_ids=restored.box_ids,
    )
