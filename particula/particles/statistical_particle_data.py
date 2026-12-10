"""Native dry statistical particles, with separate liquid water and charge."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import ClassVar

import numpy as np

from particula.particles._statistical.condensation_shape import (
    _draw_shape_members,
    _get_node_inventory,
    _get_shape_cdfs,
    _validate_shape,
)
from particula.particles.particle_data import ParticleData

# Dimension symbols: R live rows, G occupied subgroups, S dry materials,
# F = S-1 independent composition coordinates.
_SCHEMA = {
    "version": ("u1", ()),
    "registry": ("i", ("S",)),
    "rho": ("f8", ("S",)),
    "count": ("i", ("G",)),
    "row": ("i", ("G",)),
    "charge": ("i", ("G",)),
    "total": ("f8", ("R",)),
    "dom": ("i", ("R",)),
    "free": ("f4", ("R", "F")),
    "cv": ("f4", ("G",)),
    "mode": ("f4", ("G",)),
    "slopes": ("f4", ("G", "F")),
    "target": ("f8", ("G",)),
    "water": ("f8", ("R",)),
    "shares": ("u2", ("R", 3, "S1")),
    "slope_dom": ("i", ("G",)),
    "parcel_d": ("f8", ()),
    "cov_factor": ("f4", ("F", "F")),
    "row_sd": ("f4", ("R", "F")),
    "rank_scale": ("f4", ("R", "F")),
    "rank_codes": ("i1", ("R", 9, "F")),
    "rank_delta": ("f4", (65, "S")),
    "row_entropy": ("f4", ("R",)),
}


def _get_packet_dimensions(rows, groups, species):
    """Resolve the named dimensions of a statistical particle packet.

    Args:
        rows: Number of occupied statistical rows.
        groups: Number of occupied subgroups.
        species: Number of ordered dry species.

    Returns:
        Dimension sizes for rows, subgroups, dry species, independent fractions
        and the dry-plus-water axis.
    """
    return dict(R=rows, G=groups, S=species, F=species - 1, S1=species + 1)


def _get_field_shape(dimensions, axes):
    """Resolve a field’s schema axes to its concrete array shape.

    Args:
        dimensions: Mapping from schema dimension names to lengths.
        axes: Schema axes containing dimension names or fixed integer sizes.

    Returns:
        Tuple of axis lengths; scalar fields have an empty tuple.
    """
    return tuple(dimensions.get(axis, axis) for axis in axes)


def _get_singleton_packet(mass, water, charge, density, registry):
    """Encode one zero-width statistical row for every resolved member.

    Args:
        mass: Dry mass (kg) by member and species, with positive member totals.
        water: Liquid water mass (kg) per member.
        charge: Signed charge per member in elementary-charge units.
        density: Dry material densities (kg/m³) in species-column order.
        registry: Stable integer material IDs in dry-species order.

    Returns:
        Packet with detached exact masses (kg), one subgroup per member and no
        within-row spread. Empty inputs produce zero rows.
    """
    rows, species = mass.shape
    dimensions = _get_packet_dimensions(rows, rows, species)
    packet = {
        key: np.zeros(
            _get_field_shape(dimensions, axes),
            dtype="i8" if kind == "i" else kind,
        )
        for key, (kind, axes) in _SCHEMA.items()
    }
    total = mass.sum(1)
    packet.update(
        version=np.array(3, dtype="u1"),
        registry=registry.copy(),
        rho=density.copy(),
        row=np.arange(rows),
        count=np.ones(rows, dtype="i8"),
        charge=charge.astype("i8"),
        total=total,
        water=water.copy(),
        exact_mass=mass.copy(),
    )
    if rows:
        dominant_species = mass.argmax(1)
        free = np.arange(species) != dominant_species[:, None]
        fractions = mass / total[:, None]
        packet["dom"] = dominant_species
        packet["slope_dom"] = dominant_species.copy()
        packet["free"] = fractions[free].reshape(rows, species - 1).astype("f4")
        packet["shares"][:, 0] = 65535 * (np.column_stack((mass, water)) > 0)
        packet["target"] = np.cbrt((6 / np.pi) * (mass @ (1 / density)))
        packet["parcel_d"] = np.asarray(
            np.average(packet["target"], weights=total)
        )
    return packet


@dataclass
class StatisticalParticleBox:
    """One fitted box and its continuation state.

    The packet owns extensive dry mass (kg) and water (kg) per unit source
    weight, subgroup counts, elementary charges per member, and conditional
    mass/composition parameters. Each row's source weight converts its stored
    inventories to physical extensive inventories. Role 0 is core, 1 is a
    buffered daughter, 2 a source and 3 an incoming transfer.

    Attributes:
        packet: Row and subgroup arrays for the fitted mass and composition.
        weight: Physical multiplicity of each source member in a row.
        role: Core or buffer role of each live row.
        row_ids: Distinct nonnegative identifiers within the box.
        window: Maximum dry-mass ratio allowed during initial grouping.
        diameter_gain: Fraction of the diameter correction used in redraws.
        allocation: Two floating-point values retained for regrouping.
        clock: Nonnegative simulation clock retained for restart.
        rng: Unsigned root seed and consumed physics draw count.
    """

    packet: dict[str, np.ndarray]
    weight: np.ndarray
    role: np.ndarray
    row_ids: np.ndarray
    window: float
    diameter_gain: float
    allocation: np.ndarray
    clock: float
    rng: np.ndarray

    @classmethod
    def from_packet(cls, packet, *, weight=None, window=1.0, diameter_gain=1.0):
        """Copy the fitted arrays and initialize a box at the start of its run.

        Args:
            packet: Fitted box packet with row and subgroup arrays.
            weight: Physical multiplicity per source member for each row.
                Defaults to one.
            window: Upper bound on the ratio of member masses within one
                grouping window.
            diameter_gain: Fraction of the diameter correction applied to a
                diagnostic draw, in [0, 1].

        Returns:
            Owned box with core row IDs in input order and zeroed allocation,
            clock and RNG state.
        """
        owned_packet = {
            field_name: np.array(field_value, copy=True)
            for field_name, field_value in packet.items()
        }
        row_count = len(owned_packet["total"])
        return cls(
            owned_packet,
            np.ones(row_count)
            if weight is None
            else np.array(weight, dtype=float, copy=True),
            np.zeros(row_count, dtype="u1"),
            np.arange(row_count, dtype="i8"),
            window,
            diameter_gain,
            np.zeros(2),
            0.0,
            np.zeros(2, dtype="u8"),
        )

    def validate(self, species, capacity, buffer):
        """Verify the packet schema, occupied subgroups and continuation state.

        Args:
            species: Number of ordered dry species.
            capacity: Maximum number of core rows per box.
            buffer: Maximum number of buffered rows per box.

        Raises:
            ValueError: A field, mass share, exact mass, row role or
                continuation value is inconsistent with the layout.
        """
        packet = self.packet
        if "node_mass" in packet:
            _validate_shape(packet, species)
            self._validate_live_state(len(packet["total"]), capacity, buffer)
            return
        if not set(
            _SCHEMA
        ) <= packet.keys() or packet.keys() - _SCHEMA.keys() - {"exact_mass"}:
            raise ValueError("unrecognized statistical packet fields")
        row_count, subgroup_count = len(packet["total"]), len(packet["count"])
        dimensions = _get_packet_dimensions(row_count, subgroup_count, species)
        for key, (kind, axes) in _SCHEMA.items():
            field_array = packet[key]
            if not isinstance(
                field_array, np.ndarray
            ) or field_array.shape != _get_field_shape(dimensions, axes):
                raise ValueError(f"invalid statistical shape for {key}")
            dtype_ok = (
                field_array.dtype.kind in "iu"
                if kind == "i"
                else field_array.dtype == np.dtype(kind)
            )
            if not dtype_ok or not np.isfinite(field_array).all():
                raise ValueError(
                    f"invalid statistical dtype or value for {key}"
                )
        if (
            packet["version"] != 3
            or len(np.unique(packet["registry"])) != species
            or np.any(packet["rho"] <= 0)
        ):
            raise ValueError("invalid statistical format, registry or density")
        row = packet["row"].astype(np.int64)
        if (
            np.any(row < 0)
            or np.any(row >= row_count)
            or np.any(np.diff(row) < 0)
            or np.any(packet["count"] <= 0)
            or np.any(packet["total"] <= 0)
            or np.any(packet["water"] < 0)
            or np.any(packet["target"] <= 0)
        ):
            raise ValueError("invalid occupied statistical subgroup")
        by_row = np.bincount(row, minlength=row_count)
        if np.any((by_row < 1) | (by_row > 4)):
            raise ValueError(
                "each statistical row requires one to four subgroups"
            )
        if (
            np.any(packet["free"] < 0)
            or np.any(packet["free"].sum(1, dtype=float) > 1)
            or np.any(packet["mode"] < 0)
            or np.any(packet["mode"] > 1)
            or any(
                np.any(packet[field_name] < 0)
                for field_name in ("cv", "row_sd", "rank_scale", "parcel_d")
            )
            or any(
                np.any(
                    (packet[field_name] < 0) | (packet[field_name] >= species)
                )
                for field_name in ("dom", "slope_dom")
            )
            or np.any(packet["shares"].sum(1) > 65535)
        ):
            raise ValueError(
                "invalid mass fractions, triangle or subgroup allocation"
            )
        _check_shares(packet, by_row)
        _check_singletons(packet, row_count, species, by_row)
        self._validate_live_state(row_count, capacity, buffer)

    def _validate_live_state(self, row_count, capacity, buffer):
        """Validate row ownership, capacity and checkpoint continuation fields.

        Args:
            row_count: Number of occupied rows, including buffered rows.
            capacity: Maximum number of core rows per box.
            buffer: Maximum number of buffered rows per box.

        Raises:
            ValueError: Row identifiers, weights, roles, counters, allocation
                or calibration fields violate their storage constraints.
        """
        if (
            self.row_ids.shape != (row_count,)
            or self.row_ids.dtype != np.int64
            or np.any(self.row_ids < 0)
            or len(np.unique(self.row_ids)) != row_count
            or self.weight.shape != (row_count,)
            or self.weight.dtype != np.float64
            or not np.isfinite(self.weight).all()
            or np.any(self.weight <= 0)
            or self.role.shape != (row_count,)
            or self.role.dtype != np.uint8
            or np.any(self.role > 3)
            or np.sum(self.role == 0) > capacity
            or np.count_nonzero(self.role) > buffer
        ):
            raise ValueError(
                "invalid row weights, roles or statistical capacity"
            )
        if (
            self.rng.shape != (2,)
            or self.rng.dtype != np.uint64
            or self.allocation.shape != (2,)
            or self.allocation.dtype != np.float64
            or not np.isfinite(self.allocation).all()
            or not np.isfinite(
                [self.window, self.diameter_gain, self.clock]
            ).all()
            or self.window < 1
            or not 0 <= self.diameter_gain <= 1
            or self.clock < 0
        ):
            raise ValueError("invalid statistical fit or continuation state")

    def get_row_inventory(self):
        """Recover represented dry species mass for each occupied row.

        Returns:
            Array (live rows, dry species) in kg, including row multiplicities.
        """
        from particula.particles._statistical.mass_triangle import (
            _get_closed_species_columns,
        )

        packet = self.packet
        if "node_mass" in packet:
            from particula.particles._statistical.condensation_shape import (
                _get_node_inventory,
                _sum_by_group,
            )

            return self.weight[:, None] * _sum_by_group(
                packet["row"],
                _get_node_inventory(packet)[:, :-1],
                len(self.weight),
            )
        if "exact_mass" in packet:
            return packet["exact_mass"] * self.weight[:, None]
        return (packet["total"] * self.weight)[
            :, None
        ] * _get_closed_species_columns(packet["free"], packet["dom"], 1.0)

    row_inventory = get_row_inventory


@dataclass
class StatisticalParticleData:
    """Batched statistical storage with dry material names and box volumes (m³).

    Core and buffer capacities count statistical rows per box. Empty boxes
    contain zero live rows. The population read pads unused capacity with zero.

    Attributes:
        boxes: Fitted populations and continuation state in physical box order.
        species: Dry material names in the common registry order.
        volume: Represented air volume (m³) per box.
        capacity: Maximum core rows per box.
        buffer_capacity: Additional rows reserved for incoming material,
            particle sources and coagulation daughters.
        box_ids: Stable physical box identifiers used by the RNG streams.
    """

    boxes: tuple[StatisticalParticleBox, ...]
    species: tuple[str, ...]
    volume: np.ndarray
    capacity: int = 512
    buffer_capacity: int = 384
    box_ids: tuple[int, ...] | None = None
    distribution_type: ClassVar[str] = "statistical_particle"

    def __post_init__(self):
        """Assign positional box IDs when omitted and validate the population.

        Raises:
            ValueError: The supplied population fails representation
                validation.
        """
        if self.box_ids is None:
            self.box_ids = tuple(range(len(self.boxes)))
        self.validate_representation()

    def validate_representation(self):
        """Check the common material registry, represented volumes and per-box
        state.

        Raises:
            ValueError: Box IDs, materials, capacities, volumes or any packet
                field violate the statistical storage contract.
        """
        if (
            not self.boxes
            or not self.species
            or len(set(self.species)) != len(self.species)
            or any(
                not isinstance(capacity_value, str)
                or not capacity_value.strip()
                for capacity_value in self.species
            )
        ):
            raise ValueError("provide boxes and unique dry species names")
        if (
            not isinstance(self.volume, np.ndarray)
            or self.volume.shape != (self.n_boxes,)
            or self.volume.dtype != np.float64
            or not np.isfinite(self.volume).all()
            or np.any(self.volume <= 0)
        ):
            raise ValueError(
                "each statistical box requires a finite positive volume in m³"
            )
        for capacity_value, minimum in (
            (self.capacity, 1),
            (self.buffer_capacity, 0),
        ):
            if (
                isinstance(capacity_value, bool)
                or not isinstance(capacity_value, Integral)
                or capacity_value < minimum
            ):
                raise ValueError("invalid row capacity")
        if (
            self.box_ids is None
            or len(self.box_ids) != self.n_boxes
            or len(set(self.box_ids)) != self.n_boxes
            or any(
                type(box_id) is not int or box_id < 0 for box_id in self.box_ids
            )
        ):
            raise ValueError("box IDs must be distinct nonnegative integers")
        for box in self.boxes:
            box.validate(self.n_species, self.capacity, self.buffer_capacity)
            if not all(
                np.array_equal(
                    box.packet[field_name], self.boxes[0].packet[field_name]
                )
                for field_name in ("rho", "registry")
            ):
                raise ValueError(
                    "all boxes must share ordered materials and densities"
                )

    @property
    def n_boxes(self):
        """Number of independent physical boxes."""
        return len(self.boxes)

    @property
    def n_species(self):
        """Number of dry particle materials."""
        return len(self.species)

    @property
    def n_particles(self):
        """Allocated row capacity per box, including the buffer."""
        return self.capacity + self.buffer_capacity

    @property
    def density(self):
        """Dry material densities (kg/m³), returned detached."""
        return self.boxes[0].packet["rho"].copy()

    @property
    def population(self):
        """Detached extensive physical counts by box and statistical row."""
        result = np.zeros((self.n_boxes, self.n_particles))
        for box_index, box in enumerate(self.boxes):
            packet = box.packet
            result[box_index, : len(box.weight)] = (
                np.bincount(
                    packet["row"].astype(int),
                    weights=packet["count"],
                    minlength=len(box.weight),
                )
                * box.weight
            )
        return result

    @property
    def number_density(self):
        """Total represented particle count per cubic metre of air, by box."""
        return self.population.sum(1) / self.volume

    @property
    def species_mass_inventory(self):
        """Represented mass (kg), indexed by box and dry species."""
        return np.stack([box.get_row_inventory().sum(0) for box in self.boxes])

    @property
    def species_mass_density(self):
        """Dry mass (kg/m³ of air), indexed by box and dry species."""
        return self.species_mass_inventory / self.volume[:, None]

    @property
    def water_mass_inventory(self):
        """Extensive liquid water in kg per box, including buffered material."""
        return np.asarray(
            [box.weight @ box.packet["water"] for box in self.boxes]
        )

    @property
    def charge_inventory(self):
        """Net elementary charges per box, including buffered particles."""
        return np.asarray(
            [
                np.sum(
                    box.weight[box.packet["row"]]
                    * box.packet["count"]
                    * box.packet["charge"]
                )
                for box in self.boxes
            ]
        )

    def copy(self):
        """Copy each physical box independently, even with a shared source box.

        Returns:
            Independent statistical population with the same box and row IDs.
        """
        from copy import deepcopy

        # A separate deepcopy per parcel isolates its mutable packet and clock.
        owned_boxes = tuple(deepcopy(box) for box in self.boxes)
        return deepcopy(self, memo={id(self.boxes): owned_boxes})

    @classmethod
    def from_resolved(
        cls,
        particles: ParticleData,
        *,
        species,
        water_index=None,
        registry=None,
        capacity=512,
        buffer_capacity=384,
        windows=None,
        attempts=20,
    ):
        """Fit tagged resolved slots in each box independently.

        Species names and optional integer registry IDs are in dry material
        order. An optional water column is stored separately (kg, liquid water
        density 1000 kg/m³). A box fitting in the row budget retains its exact
        masses and arbitrary positive multiplicities. Larger boxes currently
        require equal active source weights.

        Args:
            particles: Resolved CPU data; masses are kg per member.
            species: Ordered names of the dry particle materials.
            water_index: Optional index of the liquid-water lane.
            registry: Optional stable integer material IDs in dry-species order.
            capacity: Maximum number of live core statistical rows per box.
            buffer_capacity: Reserved extra rows for subsequent processes.
            windows: Candidate maximum/minimum dry-mass ratios per group.
                Defaults to the cubes of 1.05, 1.10 and 1.20.
            attempts: Direct split/merge attempts per feasible candidate.

        Returns:
            An independent population with a per-box selected mass window and
            diameter gain. Window selection uses four held-out calibration
            draws. Ties favor the narrower window.

        Raises:
            ValueError: For malformed inputs, unequal active weights in
                a compressed fit, or an infeasible row budget.
        """
        from particula.particles._statistical.fit import (
            WINDOWS,
            _fit_statistical_box,
        )

        if (
            not isinstance(particles, ParticleData)
            or particles.distribution_type != "particle_resolved"
        ):
            raise ValueError(
                "statistical fitting requires tagged particle_resolved input"
            )
        particles.validate_representation()
        dry_columns, species, material_ids = _get_material_columns(
            particles, species, water_index, registry
        )
        if (
            isinstance(capacity, bool)
            or not isinstance(capacity, Integral)
            or capacity < 1
        ):
            raise ValueError("capacity must be a positive row count")
        if (
            isinstance(attempts, bool)
            or not isinstance(attempts, Integral)
            or attempts < 0
        ):
            raise ValueError("attempts must be a nonnegative integer")
        windows = tuple(WINDOWS if windows is None else windows)
        if not windows or not np.isfinite(windows).all() or min(windows) < 1:
            raise ValueError(
                "hard mass window ratios must be finite and at least one"
            )
        density = particles.density[dry_columns].astype(float)
        if not np.isfinite(density).all() or np.any(density <= 0):
            raise ValueError(
                "dry material densities must be finite and positive"
            )
        boxes = []
        for masses, multiplicities, charge in zip(
            particles.masses,
            particles.population,
            particles.charge,
            strict=True,
        ):
            mass, water, member_charge, weight = _get_active_members(
                masses, multiplicities, charge, dry_columns, water_index
            )
            if len(mass) <= capacity:
                packet = _get_singleton_packet(
                    mass, water, member_charge, density, material_ids
                )
                window = gain = 1.0
            else:
                if np.any(weight != weight[0]):
                    raise ValueError(
                        "compressed fits require equal source weights"
                    )
                packet, window, gain = _fit_statistical_box(
                    (mass, water, member_charge),
                    density,
                    material_ids,
                    capacity,
                    windows,
                    attempts,
                )
                weight = np.full(len(packet["total"]), weight[0])
            boxes.append(
                StatisticalParticleBox.from_packet(
                    packet, weight=weight, window=window, diameter_gain=gain
                )
            )
        return cls(
            tuple(boxes),
            species,
            particles.volume.astype(float, copy=True),
            capacity,
            buffer_capacity,
        )

    def next_physics_seed(self, box):
        """Advance one box-local RNG counter and return its next physics seed.

        Args:
            box: Positional index of the physical box.

        Returns:
            Unsigned 64-bit seed as a Python integer, derived from root seed,
            stable box ID and counter before increment.

        Raises:
            OverflowError: The unsigned 64-bit draw counter is exhausted.
        """
        state = self.boxes[box].rng
        counter = int(state[1])
        if counter == np.iinfo(np.uint64).max:
            raise OverflowError("statistical particle RNG counter exhausted")
        seed = np.random.SeedSequence(
            [int(state[0]), self.box_ids[box], counter]
        )
        value = int(seed.generate_state(1, dtype=np.uint64)[0])
        state[1] = counter + 1
        return value

    def materialize(self, box, *, seed):
        """Reconstruct a detached resolved population for a single diagnostic
        draw.

        Args:
            box: Positional index of the physical box.
            seed: Nonnegative seed for this diagnostic draw, independent of
                physics counters.

        Returns:
            One resolved CPU box with dry species in registry order, water in
            the final column and row source weights as multiplicities. Exact
            rows retain their source masses. Evolved rows stratify draws along
            each flank and balance their mean coordinate to preserve the
            represented number and each material inventory.

        Raises:
            ValueError: The diagnostic seed is negative or is not an integer.
        """
        from particula.particles._statistical.redraw import (
            _draw_statistical_members,
        )

        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("diagnostic seed must be a nonnegative integer")
        box_state = self.boxes[box]
        packet = box_state.packet
        if "node_mass" in packet:
            values, weights, charges = _draw_shape_members(
                packet, box_state.weight, seed
            )
            return ParticleData(
                masses=values[None],
                population=weights[None],
                charge=charges[None],
                density=np.r_[packet["rho"], 1000.0],
                volume=self.volume[[box]],
                distribution_type="particle_resolved",
            )
        if "exact_mass" in packet:
            mass, water, charge = (
                packet["exact_mass"],
                packet["water"],
                packet["charge"],
            )
        else:
            mass, water, charge = _draw_statistical_members(
                packet, seed, box_state.diameter_gain
            )
        rows = np.repeat(packet["row"].astype(int), packet["count"].astype(int))
        return ParticleData(
            masses=np.column_stack((mass, water))[None, :, :],
            population=box_state.weight[rows][None, :].copy(),
            charge=charge.astype(float)[None, :],
            density=np.r_[packet["rho"], 1000.0],
            volume=self.volume[[box]],
            distribution_type="particle_resolved",
        )

    def get_distributions(self, box, diameter, fraction):
        """Integrate the fitted population at dry diameter and mass-fraction
        cutoffs.

        Args:
            box: Positional index of the physical box.
            diameter: Nondecreasing dry diameter cutoffs (m), including any
                zero cutoff.
            fraction: Nondecreasing dry species mass fractions in [0, 1].

        Returns:
            Cumulative extensive arrays. The number and dry_mass vectors give
            counts and kg by diameter. The species_by_size and
            species_by_fraction matrices give kg of each species by diameter
            and by its own fraction, respectively. An absent species
            contributes zero kg.

        Raises:
            ValueError: Cutoffs are nonfinite, unordered, outside their domains
                or not one-dimensional.
        """
        from particula.particles._statistical.integrals import (
            _get_fitted_row_cdfs,
        )

        box_state = self.boxes[box]
        packet = box_state.packet
        diameter_cutoffs = np.asarray(diameter, dtype=float)
        fraction_cutoffs = np.asarray(fraction, dtype=float)
        if (
            any(
                cutoffs.ndim != 1
                or not np.isfinite(cutoffs).all()
                or np.any(np.diff(cutoffs) < 0)
                for cutoffs in (diameter_cutoffs, fraction_cutoffs)
            )
            or np.any(diameter_cutoffs < 0)
            or np.any((fraction_cutoffs < 0) | (fraction_cutoffs > 1))
        ):
            raise ValueError(
                "expected ordered nonnegative diameters and fractions in [0,1]"
            )
        if "node_mass" in packet:
            return _get_shape_cdfs(
                packet,
                diameter_cutoffs,
                fraction_cutoffs,
                box_state.weight[packet["row"]],
            )
        species_count = self.n_species
        number = np.zeros(len(diameter_cutoffs))
        mass = np.zeros(len(diameter_cutoffs))
        species_by_size = np.zeros((species_count, len(diameter_cutoffs)))
        species_by_fraction = np.zeros((species_count, len(fraction_cutoffs)))
        if "exact_mass" in packet:
            species_masses = packet["exact_mass"]
            weights = box_state.weight
            for diameter_index, cut in enumerate(diameter_cutoffs):
                included_weights = weights * (packet["target"] <= cut)
                species_by_size[:, diameter_index] = (
                    included_weights @ species_masses
                )
                mass[diameter_index] = species_by_size[:, diameter_index].sum()
                number[diameter_index] = included_weights.sum()
            for fraction_index, cut in enumerate(fraction_cutoffs):
                species_by_fraction[:, fraction_index] = weights @ (
                    species_masses
                    * (species_masses / packet["total"][:, None] <= cut)
                )
        else:
            grid = (
                diameter_cutoffs,
                np.tile(fraction_cutoffs, (species_count, 1)),
            )
            values = box_state.weight @ _get_fitted_row_cdfs(
                packet, grid, species_weighted=True
            )
            first = len(diameter_cutoffs)
            last = (2 + species_count) * first
            number = values[:first]
            mass = values[first : 2 * first]
            species_by_size = values[2 * first : last].reshape(
                species_count, first
            )
            species_by_fraction = values[last:].reshape(
                species_count, len(fraction_cutoffs)
            )
        return dict(
            number=number,
            dry_mass=mass,
            species_by_size=species_by_size,
            species_by_fraction=species_by_fraction,
        )

    def get_mass_weighted_diameter(self):
        """Average stored subgroup dry diameters by represented dry mass.

        Returns:
            One diameter (m) per box, or NaN for an empty box.
        """
        from particula.particles._statistical.composition import (
            _get_subgroup_inventories,
        )

        mean_diameters = np.full(self.n_boxes, np.nan)
        for box_index, box in enumerate(self.boxes):
            packet = box.packet
            if "node_mass" in packet:
                weights = (
                    _get_node_inventory(packet)[:, :-1].sum(1)
                    * box.weight[packet["row"]]
                )
                if weights.any():
                    mean_diameters[box_index] = np.average(
                        packet["target"], weights=weights
                    )
                continue
            if len(box.weight):
                subgroup_packet = (
                    packet
                    if "exact_mass" in packet
                    else _get_subgroup_inventories(packet)
                )
                mean_diameters[box_index] = np.average(
                    subgroup_packet["target"],
                    weights=subgroup_packet["total"]
                    * box.weight[subgroup_packet["row"]],
                )
        return mean_diameters

    # Original diagnostic spellings remain usable by early callers.
    distributions = get_distributions
    mass_weighted_diameter = get_mass_weighted_diameter


def _get_active_members(
    masses, multiplicities, charge, dry_columns, water_index
):
    """Extract active resolved members in contiguous dry-species order.

    Args:
        masses: Resolved slot masses (kg), including the optional water column.
        multiplicities: Physical count represented by each source slot.
        charge: Signed charge per member in elementary-charge units.
        dry_columns: Boolean material-column mask selecting dry species.
        water_index: Source water column index, or None for a dry population.

    Returns:
        Dry masses (members, species) in kg, water masses (kg), signed
        elementary charges and positive multiplicities.

    Raises:
        ValueError: A slot has invalid charge, mass or weight, an inactive slot
            retains material or charge, or an active slot lacks dry mass.
    """
    active = multiplicities > 0
    if (
        not np.isfinite(multiplicities).all()
        or np.any(multiplicities < 0)
        or not np.isfinite(masses).all()
        or np.any(masses < 0)
        or not np.isfinite(charge).all()
        or np.any(masses[~active] != 0)
        or np.any(charge[~active] != 0)
        or np.any(charge != np.trunc(charge))
        or np.any(abs(charge) > np.iinfo(np.int32).max)
    ):
        raise ValueError(
            "invalid mass, charge or multiplicity in resolved slots"
        )
    # Canonical member-major order keeps the reduction path independent of
    # whether a water column was removed or the input was a strided view.
    mass = np.ascontiguousarray(masses[active][:, dry_columns], dtype=float)
    if np.any(mass.sum(1) <= 0):
        raise ValueError(
            "each occupied statistical member must have positive dry mass"
        )
    water = (
        np.zeros(len(mass))
        if water_index is None
        else masses[active, water_index].astype(float)
    )
    member_charge = charge[active]
    weight = multiplicities[active]
    return mass, water, member_charge, weight


def _check_singletons(packet, row_count, species, by_row):
    """Verify exact singleton masses against the fitted row inventories.

    Args:
        packet: Fitted box packet with row and subgroup arrays.
        row_count: Occupied row count.
        species: Number of ordered dry species.
        by_row: Occupied subgroup count per statistical row.

    Raises:
        ValueError: Exact masses have invalid shape, dtype or inventory, or a
            row represents multiple members.
    """
    if "exact_mass" in packet:
        exact_masses = packet["exact_mass"]
        if (
            exact_masses.shape != (row_count, species)
            or exact_masses.dtype != np.float64
            or not np.isfinite(exact_masses).all()
            or np.any(exact_masses < 0)
            or not np.array_equal(exact_masses.sum(1), packet["total"])
            or not np.all(by_row == 1)
            or not np.all(packet["count"] == 1)
        ):
            raise ValueError("invalid exact singleton masses")


def _get_material_columns(particles, species, water_index, registry):
    """Bind the dry material columns, stable registry and optional liquid
    water.

    Args:
        particles: Native CPU particle population.
        species: Names of the dry materials in source column order.
        water_index: Optional source water column; its density must be 1000
            kg/m³.
        registry: Optional distinct nonnegative dry material IDs representable
            as int32.

    Returns:
        Boolean dry-column mask, tuple of dry species names and ordered integer
        registry.

    Raises:
        ValueError: The water index or density, dry species count or registry
            IDs are invalid.
    """
    dry_columns = np.ones(particles.n_species, dtype=bool)
    if water_index is not None:
        if (
            isinstance(water_index, bool)
            or not isinstance(water_index, Integral)
            or not 0 <= int(water_index) < len(dry_columns)
        ):
            raise ValueError("invalid water index")
        if particles.density[water_index] != 1000:
            raise ValueError(
                "the fitted liquid water density must be 1000 kg/m³"
            )
        dry_columns[water_index] = False
    species = tuple(species)
    if not 0 < len(species) <= 256 or len(species) != dry_columns.sum():
        raise ValueError("supply one name for each dry material (1 to 256)")
    material_ids = np.asarray(
        np.arange(len(species)) if registry is None else registry
    )
    if (
        material_ids.shape != (len(species),)
        or material_ids.dtype.kind not in "iu"
        or np.any(material_ids < 0)
        or np.any(material_ids > np.iinfo(np.int32).max)
        or len(np.unique(material_ids)) != len(species)
    ):
        raise ValueError(
            "dry material registry requires distinct nonnegative int32 IDs"
        )
    return dry_columns, species, material_ids


def _check_shares(packet, subgroups):
    """Validate encoded dry and water shares against subgroup occupancy.

    Args:
        packet: Fitted box packet with row and subgroup arrays.
        subgroups: Number of occupied subgroups per row.

    Raises:
        ValueError: An empty subgroup or absent species receives mass, or an
            occupied subgroup contains no dry mass.
    """
    from particula.particles._statistical.mass_triangle import (
        _get_closed_species_columns,
    )

    present = np.column_stack(
        (
            _get_closed_species_columns(packet["free"], packet["dom"], 1) > 0,
            packet["water"] > 0,
        )
    )
    if "exact_mass" in packet:
        present[:, :-1] = packet["exact_mass"] > 0
    shares = packet["shares"].astype(np.int64)
    last = np.where(present, 65535 - shares.sum(1), 0)
    parts = np.concatenate((shares, last[:, None, :]), axis=1)
    live = np.arange(4) < subgroups[:, None]
    if (
        np.any(parts[~live])
        or np.any((parts > 0) & ~present[:, None, :])
        or np.any(parts[:, :, :-1].sum(2)[live] == 0)
    ):
        raise ValueError(
            "subgroup shares disagree with occupied species or rows"
        )


def _reject_statistical_dynamics(particles, process):
    """Reject statistical storage before a process reads ordinary particle
    arrays.

    Args:
        particles: Native CPU particle population.
        process: Process name for the diagnostic message.

    Raises:
        NotImplementedError: The supplied process has no statistical particle
            implementation.
    """
    if isinstance(particles, StatisticalParticleData):
        raise NotImplementedError(
            f"{process} does not yet accept statistical particles"
        )
