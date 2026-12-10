"""Native dry statistical particles, with separate liquid water and charge."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import ClassVar

import numpy as np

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


def _dims(rows, groups, species):
    return dict(R=rows, G=groups, S=species, F=species - 1, S1=species + 1)


def _shape(dimensions, axes):
    return tuple(dimensions.get(x, x) for x in axes)


def _identity(mass, water, charge, density, registry):
    """Encode zero-width rows. Keep original species masses for lossless
    reads.
    """
    rows, species = mass.shape
    dims = _dims(rows, rows, species)
    packet = {
        key: np.zeros(_shape(dims, axes), dtype="i8" if kind == "i" else kind)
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
        dom = mass.argmax(1)
        free = np.arange(species) != dom[:, None]
        fractions = mass / total[:, None]
        packet["dom"] = dom
        packet["slope_dom"] = dom.copy()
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
        """Own a version-3 fitted archive and initialize clean continuation."""
        p = {k: np.array(v, copy=True) for k, v in packet.items()}
        n = len(p["total"])
        return cls(
            p,
            np.ones(n)
            if weight is None
            else np.array(weight, dtype=float, copy=True),
            np.zeros(n, dtype="u1"),
            np.arange(n, dtype="i8"),
            window,
            diameter_gain,
            np.zeros(2),
            0.0,
            np.zeros(2, dtype="u8"),
        )

    def validate(self, species, capacity, buffer):
        """Check packet dimensions, numeric domains, occupancy and closure."""
        p = self.packet
        if not set(_SCHEMA) <= p.keys() or p.keys() - _SCHEMA.keys() - {
            "exact_mass"
        }:
            raise ValueError("unrecognized statistical packet fields")
        r, g = len(p["total"]), len(p["count"])
        dimensions = _dims(r, g, species)
        for key, (kind, axes) in _SCHEMA.items():
            a = p[key]
            if not isinstance(a, np.ndarray) or a.shape != _shape(
                dimensions, axes
            ):
                raise ValueError(f"invalid statistical shape for {key}")
            dtype_ok = (
                a.dtype.kind in "iu"
                if kind == "i"
                else a.dtype == np.dtype(kind)
            )
            if not dtype_ok or not np.isfinite(a).all():
                raise ValueError(
                    f"invalid statistical dtype or value for {key}"
                )
        if (
            p["version"] != 3
            or len(np.unique(p["registry"])) != species
            or np.any(p["rho"] <= 0)
        ):
            raise ValueError("invalid statistical format, registry or density")
        row = p["row"].astype(np.int64)
        if (
            np.any(row < 0)
            or np.any(row >= r)
            or np.any(np.diff(row) < 0)
            or np.any(p["count"] <= 0)
            or np.any(p["total"] <= 0)
            or np.any(p["water"] < 0)
            or np.any(p["target"] <= 0)
        ):
            raise ValueError("invalid occupied statistical subgroup")
        by_row = np.bincount(row, minlength=r)
        if np.any((by_row < 1) | (by_row > 4)):
            raise ValueError(
                "each statistical row requires one to four subgroups"
            )
        if (
            np.any(p["free"] < 0)
            or np.any(p["free"].sum(1, dtype=float) > 1)
            or np.any(p["mode"] < 0)
            or np.any(p["mode"] > 1)
            or any(
                np.any(p[k] < 0)
                for k in ("cv", "row_sd", "rank_scale", "parcel_d")
            )
            or any(
                np.any((p[k] < 0) | (p[k] >= species))
                for k in ("dom", "slope_dom")
            )
            or np.any(p["shares"].sum(1) > 65535)
        ):
            raise ValueError(
                "invalid mass fractions, triangle or subgroup allocation"
            )
        _check_shares(p, by_row)
        _check_singletons(p, r, species, by_row)
        self._validate_live_state(r, capacity, buffer)

    def _validate_live_state(self, r, capacity, buffer):
        if (
            self.row_ids.shape != (r,)
            or self.row_ids.dtype != np.int64
            or np.any(self.row_ids < 0)
            or len(np.unique(self.row_ids)) != r
            or self.weight.shape != (r,)
            or self.weight.dtype != np.float64
            or not np.isfinite(self.weight).all()
            or np.any(self.weight <= 0)
            or self.role.shape != (r,)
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

    def row_inventory(self):
        """Return weighted dry species inventories (kg) by row."""
        from particula.particles._statistical.mass_triangle import expand

        p = self.packet
        if "exact_mass" in p:
            return p["exact_mass"] * self.weight[:, None]
        return (p["total"] * self.weight)[:, None] * expand(
            p["free"], p["dom"], 1.0
        )


@dataclass
class StatisticalParticleData:
    """Batched statistical storage with dry material names and box volumes (m³).

    Core and buffer capacities count statistical rows per box. Empty boxes
    contain zero live rows. The population read pads unused capacity with zero.
    """

    boxes: tuple[StatisticalParticleBox, ...]
    species: tuple[str, ...]
    volume: np.ndarray
    capacity: int = 512
    buffer_capacity: int = 384
    box_ids: tuple[int, ...] | None = None
    distribution_type: ClassVar[str] = "statistical_particle"

    def __post_init__(self):
        """Validate storage before exposing the carrier."""
        if self.box_ids is None:
            self.box_ids = tuple(range(len(self.boxes)))
        self.validate_representation()

    def validate_representation(self):
        """Validate the complete box layout without changing any state."""
        if (
            not self.boxes
            or not self.species
            or len(set(self.species)) != len(self.species)
            or any(
                not isinstance(n, str) or not n.strip() for n in self.species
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
        for n, minimum in ((self.capacity, 1), (self.buffer_capacity, 0)):
            if (
                isinstance(n, bool)
                or not isinstance(n, Integral)
                or n < minimum
            ):
                raise ValueError("invalid row capacity")
        if (
            self.box_ids is None
            or len(self.box_ids) != self.n_boxes
            or len(set(self.box_ids)) != self.n_boxes
            or any(type(i) is not int or i < 0 for i in self.box_ids)
        ):
            raise ValueError("box IDs must be distinct nonnegative integers")
        for box in self.boxes:
            box.validate(self.n_species, self.capacity, self.buffer_capacity)
            if not all(
                np.array_equal(box.packet[k], self.boxes[0].packet[k])
                for k in ("rho", "registry")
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
        for i, b in enumerate(self.boxes):
            p = b.packet
            result[i, : len(b.weight)] = (
                np.bincount(
                    p["row"].astype(int),
                    weights=p["count"],
                    minlength=len(b.weight),
                )
                * b.weight
            )
        return result

    @property
    def number_density(self):
        """Physical particle number density (m⁻³) by box."""
        return self.population.sum(1) / self.volume

    @property
    def species_mass_inventory(self):
        """Extensive dry species mass (kg) per box."""
        return np.stack([box.row_inventory().sum(0) for box in self.boxes])

    @property
    def species_mass_density(self):
        """Dry species mass per unit air volume (kg/m³)."""
        return self.species_mass_inventory / self.volume[:, None]

    @property
    def water_mass_inventory(self):
        """Extensive liquid water in kg per box, including buffered material."""
        return np.asarray([b.weight @ b.packet["water"] for b in self.boxes])

    @property
    def charge_inventory(self):
        """Net elementary charges per box across all charge classes."""
        return np.asarray(
            [
                np.sum(
                    b.weight[b.packet["row"]]
                    * b.packet["count"]
                    * b.packet["charge"]
                )
                for b in self.boxes
            ]
        )

    def copy(self):
        """Deep-copy all numeric and continuation state."""
        from copy import deepcopy

        return deepcopy(self)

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
            ValueError: For malformed inputs, unsupported fractional-weight
                compression, or a row budget that cannot satisfy any window.
        """
        from particula.particles._statistical.fit import WINDOWS, fit_box

        if (
            not isinstance(particles, ParticleData)
            or particles.distribution_type != "particle_resolved"
        ):
            raise ValueError(
                "statistical fitting requires tagged particle_resolved input"
            )
        particles.validate_representation()
        dry, species, reg = _materials(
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
        density = particles.density[dry].astype(float)
        if not np.isfinite(density).all() or np.any(density <= 0):
            raise ValueError(
                "dry material densities must be finite and positive"
            )
        boxes = []
        for masses, pop, charge in zip(
            particles.masses,
            particles.population,
            particles.charge,
            strict=True,
        ):
            mass, water, q, weight = _active_members(
                masses, pop, charge, dry, water_index
            )
            if len(mass) <= capacity:
                packet = _identity(mass, water, q, density, reg)
                window = gain = 1.0
            else:
                if np.any(weight != weight[0]):
                    raise ValueError(
                        "compressed fits require equal source weights"
                    )
                packet, window, gain = fit_box(
                    (mass, water, q), density, reg, capacity, windows, attempts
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

        The stream is identified by its root seed and stable physical box ID.
        Checkpoints persist both the root seed and the consumed draw counter.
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
        """Draw one resolved box for diagnostics, returning water in the
        last lane.

        The result's multiplicities are the fitted source weights. A caller
        supplied seed is independent of every physics RNG counter.
        """
        from particula.particles._statistical.redraw import draw

        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("diagnostic seed must be a nonnegative integer")
        b = self.boxes[box]
        p = b.packet
        if "exact_mass" in p:
            mass, water, charge = p["exact_mass"], p["water"], p["charge"]
        else:
            mass, water, charge = draw(p, seed, b.diameter_gain)
        rows = np.repeat(p["row"].astype(int), p["count"].astype(int))
        return ParticleData(
            masses=np.column_stack((mass, water))[None, :, :],
            population=b.weight[rows][None, :].copy(),
            charge=charge.astype(float)[None, :],
            density=np.r_[p["rho"], 1000.0],
            volume=self.volume[[box]],
            distribution_type="particle_resolved",
        )

    def distributions(self, box, diameter, fraction):
        """Integrate number, dry mass and species CDFs at supplied cutoffs.

        Diameter cutoffs are dry diameters in m. Fractions are dimensionless.
        Returns cumulative extensive counts and kg; normalize by the relevant
        inventory when a relative CDF is needed. The composition CDF weights
        each species by its own mass. A missing species returns zero kg.
        """
        from particula.particles._statistical.integrals import direct

        b = self.boxes[box]
        p = b.packet
        d = np.asarray(diameter, dtype=float)
        f = np.asarray(fraction, dtype=float)
        if (
            any(
                v.ndim != 1
                or not np.isfinite(v).all()
                or np.any(np.diff(v) < 0)
                for v in (d, f)
            )
            or np.any(d < 0)
            or np.any((f < 0) | (f > 1))
        ):
            raise ValueError(
                "expected ordered nonnegative diameters and fractions in [0,1]"
            )
        s = self.n_species
        number = np.zeros(len(d))
        mass = np.zeros(len(d))
        size = np.zeros((s, len(d)))
        chem = np.zeros((s, len(f)))
        if "exact_mass" in p:
            m = p["exact_mass"]
            weights = b.weight
            for j, cut in enumerate(d):
                w = weights * (p["target"] <= cut)
                size[:, j] = w @ m
                mass[j] = size[:, j].sum()
                number[j] = w.sum()
            for k, cut in enumerate(f):
                chem[:, k] = weights @ (m * (m / p["total"][:, None] <= cut))
        else:
            grid = (d, np.tile(f, (s, 1)))
            values = b.weight @ direct(p, grid, species_weighted=True)
            first = len(d)
            last = (2 + s) * first
            number = values[:first]
            mass = values[first : 2 * first]
            size = values[2 * first : last].reshape(s, first)
            chem = values[last:].reshape(s, len(f))
        return dict(
            number=number,
            dry_mass=mass,
            species_by_size=size,
            species_by_fraction=chem,
        )

    def mass_weighted_diameter(self):
        """Return fitted dry-mass-weighted mean diameter in m for each box."""
        from particula.particles._statistical.composition import unpack

        out = np.full(self.n_boxes, np.nan)
        for i, b in enumerate(self.boxes):
            p = b.packet
            if len(b.weight):
                z = p if "exact_mass" in p else unpack(p)
                out[i] = np.average(
                    z["target"], weights=z["total"] * b.weight[z["row"]]
                )
        return out


def _active_members(masses, pop, charge, dry, water_index):
    """Extract occupied resolved slots and verify structural zeros."""
    active = pop > 0
    if (
        not np.isfinite(pop).all()
        or np.any(pop < 0)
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
    mass = np.ascontiguousarray(masses[active][:, dry], dtype=float)
    if np.any(mass.sum(1) <= 0):
        raise ValueError(
            "each occupied statistical member must have positive dry mass"
        )
    water = (
        np.zeros(len(mass))
        if water_index is None
        else masses[active, water_index].astype(float)
    )
    q = charge[active]
    weight = pop[active]
    return mass, water, q, weight


def _check_singletons(p, r, species, by_row):
    """Require lossless identity rows to describe the same inventories."""
    if "exact_mass" in p:
        a = p["exact_mass"]
        if (
            a.shape != (r, species)
            or a.dtype != np.float64
            or not np.isfinite(a).all()
            or np.any(a < 0)
            or not np.array_equal(a.sum(1), p["total"])
            or not np.all(by_row == 1)
            or not np.all(p["count"] == 1)
        ):
            raise ValueError("invalid exact singleton masses")


def _materials(particles, species, water_index, registry):
    """Bind ordered dry material lanes and the optional water lane."""
    dry = np.ones(particles.n_species, dtype=bool)
    if water_index is not None:
        if (
            isinstance(water_index, bool)
            or not isinstance(water_index, Integral)
            or not 0 <= int(water_index) < len(dry)
        ):
            raise ValueError("invalid water index")
        if particles.density[water_index] != 1000:
            raise ValueError(
                "the fitted liquid water density must be 1000 kg/m³"
            )
        dry[water_index] = False
    species = tuple(species)
    if not 0 < len(species) <= 256 or len(species) != dry.sum():
        raise ValueError("supply one name for each dry material (1 to 256)")
    reg = np.asarray(np.arange(len(species)) if registry is None else registry)
    if (
        reg.shape != (len(species),)
        or reg.dtype.kind not in "iu"
        or np.any(reg < 0)
        or np.any(reg > np.iinfo(np.int32).max)
        or len(np.unique(reg)) != len(species)
    ):
        raise ValueError(
            "dry material registry requires distinct nonnegative int32 IDs"
        )
    return dry, species, reg


def _check_shares(p, subgroups):
    """Reject inventory assigned to unoccupied subgroups or empty subgroups."""
    from particula.particles._statistical.mass_triangle import expand

    present = np.column_stack(
        (expand(p["free"], p["dom"], 1) > 0, p["water"] > 0)
    )
    if "exact_mass" in p:
        present[:, :-1] = p["exact_mass"] > 0
    shares = p["shares"].astype(np.int64)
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


def require_existing_dynamics(particles, process):
    """Reject statistical storage before a legacy process inspects its lanes."""
    if isinstance(particles, StatisticalParticleData):
        raise NotImplementedError(
            f"{process} does not yet accept statistical particles"
        )
