"""Admit external emissions and gas-backed birth into fixed statistical rows."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np

from particula import _cpu_batch
from particula._citation_guard import unqualified
from particula.aerosol_validation import validate_aerosol_structure
from particula.box_process import validate_time
from particula.dynamics.nucleation.particle_source import (
    PotentialEventData,
    finalize_particle_source,
)
from particula.dynamics.nucleation.species_mapping import (
    get_nucleation_source_mass,
)
from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
    _get_initial_cloud_allocation,
    _get_shape_packet,
)
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT
from particula.particles.statistical_exchange import _get_rebuilt_origins
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)
from particula.runnable import _bind_cycle_clocks, _cycle_clock

DEFAULT_MAXIMUM_SLOT_WEIGHT = np.finfo(np.float64).max
SOURCE_GAS_DEBIT_RTOL = 1e-4


@dataclass(frozen=True)
class StatisticalSourceLedger:
    """Admitted number, dry kg, liquid water kg and elementary charge by box."""

    number: np.ndarray
    species_mass: np.ndarray
    water_mass: np.ndarray
    charge: np.ndarray


def get_source_ledger(number, mass, charge):
    """Compute extensive inventories for one admitted point source per box.

    Args:
        number: Admitted physical counts.
        mass: Member wet mass in kg, dry species followed by water.
        charge: Integer elementary charge per member.

    Returns:
        Detached extensive ledger with one entry per physical box.
    """
    with np.errstate(over="raise", invalid="raise"):
        wet = number[:, None] * mass
        return StatisticalSourceLedger(
            number.copy(),
            wet[:, :-1].copy(),
            wet[:, -1].copy(),
            number * charge,
        )


def get_source_inputs(
    particles, number, member_mass, charge, maximum_slot_weight
):
    """Validate and broadcast the external source without changing a parcel.

    Args:
        particles: Statistical material registry and physical boxes.
        number: Physical count per box, scalar or vector.
        member_mass: Dry species then water (kg/member), common or per box.
        charge: Integer elementary charge, common or per box.
        maximum_slot_weight: Maximum physical count per source row.

    Returns:
        Detached arrays of counts, wet member masses and int64 charges.
    """
    if (
        isinstance(maximum_slot_weight, (bool, np.bool_))
        or not isinstance(maximum_slot_weight, Real)
        or not np.isfinite(maximum_slot_weight)
        or maximum_slot_weight <= 0
    ):
        raise ValueError("maximum_slot_weight must be finite and positive")
    values = []
    for label, raw, suffix in (
        ("number", number, ()),
        ("member_mass", member_mass, (particles.n_species + 1,)),
        ("charge", charge, ()),
    ):
        array = np.asarray(raw)
        shape = (particles.n_boxes, *suffix)
        if (
            array.dtype.kind not in "iuf"
            or array.shape not in (suffix, shape)
            or not np.isfinite(array).all()
        ):
            raise ValueError(
                f"invalid statistical source {label} shape or values"
            )
        values.append(np.broadcast_to(array, shape))
    count, mass, charges = values
    if (
        np.any(count < 0)
        or np.any(mass < 0)
        or np.any((count > 0) & ~(mass > 0).any(1))
    ):
        raise ValueError("positive source count requires positive member mass")
    if any(
        int(value) != value or not -(2**63) <= int(value) < 2**63
        for value in charges
    ):
        raise ValueError(
            "statistical source charge must be integral within int64"
        )
    with np.errstate(over="raise"):
        count = count.astype(float)
        mass = mass.astype(float)
    # The shape packet stores the first dry-mass-weighted diameter moment
    # per member before applying the row multiplicity.
    dry = mass[count > 0, :-1]
    with np.errstate(over="ignore", invalid="ignore"):
        diameter = np.cbrt((dry @ (1 / particles.density)) * (6 / np.pi))
        moment = dry.sum(axis=1) * diameter
    if not np.isfinite(moment).all():
        raise ValueError("source dry mass-diameter moment exceeds fp64 range")
    return count, mass, charges.astype(np.int64)


@dataclass
class StatisticalSourceLayout:
    """Original shapes and a fixed workspace of occupied and free rows."""

    template: StatisticalParticleData
    packets: tuple
    count: np.ndarray
    mass: np.ndarray
    charge: np.ndarray
    point: np.ndarray

    @classmethod
    def from_particles(cls, particles):
        """Bind preserved flanks and identify points eligible for extra members.

        Args:
            particles: Source statistical population, fitted or already evolved.

        Returns:
            Detached layout. Vacant rows have zero count and mass.
        """
        if not isinstance(particles, StatisticalParticleData):
            raise TypeError("source requires StatisticalParticleData")
        template = particles.copy()
        template.validate_representation()
        count = template.population.copy()
        mass = np.zeros((*count.shape, template.n_species + 1))
        charge = np.zeros(count.shape, dtype=np.int64)
        point = np.ones(count.shape, dtype=bool)
        packets = tuple(
            _get_condensation_shape(box.packet, max_ranks=None)
            for box in template.boxes
        )
        for index, packet in enumerate(packets):
            box = template.boxes[index]
            # Do not reserve a new row whose stable ID cannot fit the archive.
            last_id = max(map(int, box.row_ids), default=-1)
            room = int(np.iinfo(np.int64).max) - last_id
            if room < point.shape[1] - len(box.weight):
                point[index, len(box.weight) + room :] = False
            rows = packet["row"][packet["edge_group"]]
            point[index, : len(template.boxes[index].weight)] = False
            single = np.bincount(rows)[rows] == 1
            positive = packet["node_count"] > 0
            for edge in np.flatnonzero(single & (positive.sum(1) == 1)):
                row = rows[edge]
                point[index, row] = True
                charge[index, row] = packet["charge"][
                    packet["edge_group"][edge]
                ]
                mass[index, row] = packet["node_mass"][
                    edge, np.argmax(positive[edge])
                ]
        return cls(template, packets, count, mass, charge, point)

    def restore(self, count, mass, charge, elapsed):
        """Recombine source rows with untouched fitted flanks at an observation.

        Args:
            count: Current physical count in each slot.
            mass: Current wet kg/member for point slots.
            charge: Current signed elementary charge per point.
            elapsed: Accepted simulation duration since binding (s).

        Returns:
            Independent validated statistical population.
        """
        result = self.template.copy()
        for index, box in enumerate(result.boxes):
            updated = _cycle_clock(self, index, elapsed)
            if updated is None:
                updated = box.clock + elapsed
                if not np.isfinite(updated) or (
                    elapsed > 0 and updated <= box.clock
                ):
                    raise ValueError("statistical source clock cannot advance")
            box.clock = updated
            if np.array_equal(count[index], self.count[index]):
                continue
            packet = self.packets[index]
            old = len(box.weight)
            changed = np.flatnonzero(
                count[index, :old] != self.count[index, :old]
            )
            if not packet["controller"]:
                box.allocation[0] = (
                    _get_initial_cloud_allocation(packet, box.weight)
                    if old
                    else 0.0
                )
            occupied = np.flatnonzero(count[index, old:] > 0) + old
            extra = len(occupied)
            source_mass = mass[index, occupied]
            source_count = np.tile([0.0, 1.0], (extra, 1))
            node_count = np.concatenate((packet["node_count"], source_count))
            if changed.size:
                # A refillable point has one occupied endpoint. Carry its exact
                # admitted population in the weight, even after fractional loss.
                edge_rows = packet["row"][packet["edge_group"]]
                changed_edges = np.flatnonzero(np.isin(edge_rows, changed))
                node_count[changed_edges] = node_count[changed_edges] > 0
                box.weight[changed] = count[index, changed]
            row = np.r_[packet["row"], np.arange(old, old + extra)]
            group = np.r_[
                packet["edge_group"], len(packet["row"]) + np.arange(extra)
            ]
            box.packet = _get_shape_packet(
                packet["registry"],
                packet["rho"],
                row,
                np.r_[packet["charge"], charge[index, occupied]],
                group,
                np.concatenate(
                    (
                        packet["node_mass"],
                        np.stack(
                            (np.zeros_like(source_mass), source_mass), axis=1
                        ),
                    )
                ),
                node_count,
                np.r_[
                    packet["draws"], np.ones(extra, dtype=packet["draws"].dtype)
                ],
                resolution=np.r_[
                    packet["resolution"], np.ones(extra, dtype=int)
                ],
                controller=True,
                exchange_origin=_get_rebuilt_origins(
                    self.template, index, np.arange(len(row))
                ),
            )
            free_buffer = result.buffer_capacity - np.count_nonzero(box.role)
            box.role = np.r_[
                box.role,
                np.where(np.arange(extra) < free_buffer, 2, 0).astype(np.uint8),
            ]
            last_id = max(map(int, box.row_ids), default=-1)
            if last_id + extra > np.iinfo(np.int64).max:
                raise OverflowError("statistical source row ID exhausted")
            box.row_ids = np.r_[
                box.row_ids, np.arange(1, extra + 1, dtype=np.int64) + last_id
            ]
            box.weight = np.r_[box.weight, count[index, occupied]]
        result.validate_representation()
        return result


def _admit_points(layout, number, member_mass, charge, limit):
    """Allocate exact source points on detached CPU slots in stable row order.

    Args:
        layout: Bound statistical source geometry.
        number: Requested physical counts, one per box.
        member_mass: Wet kg/member by box.
        charge: Elementary charge per member.
        limit: Maximum physical multiplicity per source row.

    Returns:
        Candidate count, mass and charge arrays; exhaustion raises atomically.
    """
    count, mass, charges = (
        layout.count.copy(),
        layout.mass.copy(),
        layout.charge.copy(),
    )
    for box, demand in enumerate(number):
        rounding = 0.0
        matches = (
            layout.point[box]
            & (count[box] > 0)
            & (charges[box] == charge[box])
            & (mass[box] == member_mass[box]).all(axis=1)
        )
        for slot in np.r_[
            np.flatnonzero(matches),
            np.flatnonzero((count[box] == 0) & layout.point[box]),
        ]:
            if demand <= 0:
                break
            added = min(demand, limit - count[box, slot])
            if added <= 0:
                continue
            total = count[box, slot] + added
            if (
                total < MIN_POSITIVE_COUNT
                or abs((total - count[box, slot]) - added) > 1e-10 * added
                or demand - added == demand
            ):
                continue
            count[box, slot] = total
            mass[box, slot], charges[box, slot] = member_mass[box], charge[box]
            # Carry the rounding error when splitting demand across slots.
            decrement = -added - rounding
            remaining = demand + decrement
            rounding = (remaining - demand) - decrement
            demand = remaining
        if demand > 0:
            raise OverflowError(
                f"statistical particle source exhausted capacity in box {box}"
            )
    return count, mass, charges


def emit_statistical_particles(
    particles,
    number,
    member_mass,
    *,
    charge=0,
    maximum_slot_weight=DEFAULT_MAXIMUM_SLOT_WEIGHT,
):
    """Inject external point particles without gas consumption or elapsed time.

    Args:
        particles: Statistical population modified only after all boxes succeed.
        number: Physical multiplicity, scalar or per box, including fractions.
        member_mass: Dry species and water kg/member (common or per-box vector).
        charge: Elementary charge per member, scalar or per box.
        maximum_slot_weight: Maximum physical count per receiving point row.

    Returns:
        Per-box admitted number, dry material mass, water and charge ledger.
        A full parcel can still accept matching points with available weight.
    """
    layout = StatisticalSourceLayout.from_particles(particles)
    counts, mass, charges = get_source_inputs(
        particles, number, member_mass, charge, maximum_slot_weight
    )
    ledger = get_source_ledger(counts, mass, charges)
    if not np.any(counts):
        return ledger
    candidate = _admit_points(
        layout, counts, mass, charges, maximum_slot_weight
    )
    particles.boxes = layout.restore(*candidate, elapsed=0).boxes
    return ledger


def validate_statistical_source(
    process,
    particles,
    gas,
    environment,
    *,
    domain_only=False,
    defer_saturation=False,
    defer_precursor=False,
):
    """Check mappings, physical forcing and fixed-capacity source controls.

    Args:
        process: Configured native Nucleation runnable.
        particles: Statistical particles sharing the full box order.
        gas: Full mutable gas inventory (kg/m³).
        environment: Native air temperature, pressure and saturation ratios.
        domain_only: Validate support without duplicating device rate work.
        defer_saturation: In domain-only checks, leave the gate to the
            operation that reads the refreshed ratio after preceding writers.
        defer_precursor: When retaining gas between CPU cycles, check the
            concentration interval at the source after earlier gas writers.

    Returns:
        Potential formation rates (m⁻³ s⁻¹) evaluated by the native strategy.
    """
    from particula.dynamics.nucleation.particle_source import _validate_gas

    validate_aerosol_structure(particles, gas, environment)
    _validate_gas(gas, particles.n_boxes, gas.n_species)
    if not all(
        np.isfinite(value).all() and np.all(value > 0)
        for value in (environment.temperature, environment.pressure)
    ):
        raise ValueError(
            "source requires positive finite temperature and pressure"
        )
    control, source = process.commit_config, process.source_config
    precursor = source.precursor_index
    if precursor >= gas.n_species:
        raise ValueError("precursor_index is out of range for gas species")
    strategy = source.strategy
    get_nucleation_source_mass(
        particles.n_species,
        gas,
        source.species_map,
        np.asarray(strategy.injection_composition.molecule_counts),
    )
    if control.exhaustion_controls.representative_volume_scaling:
        raise ValueError(
            "statistical source requires fixed physical box volumes"
        )
    if any(
        getattr(control, key).shape != (particles.n_boxes,)
        for key in ("requested_scale", "minimum_scale", "minimum_volume")
    ):
        raise ValueError("source control sidecars must match the box count")
    if not (
        np.isfinite(control.minimum_volume).all()
        and np.all(control.minimum_volume > 0)
        and np.all(control.minimum_scale > 0)
        and np.all(control.minimum_scale <= control.requested_scale)
        and np.all(control.requested_scale <= 1)
    ):
        raise ValueError("invalid representative-volume scaling configuration")
    if (
        int(control.source_charge) != control.source_charge
        or not -(2**63) <= int(control.source_charge) < 2**63
    ):
        raise ValueError(
            "statistical source charge must be integral within int64"
        )
    if (
        gas.concentration.dtype != np.float64
        or not gas.concentration.flags.c_contiguous
        or not gas.concentration.flags.writeable
    ):
        raise ValueError(
            "statistical birth requires writable contiguous float64 gas"
        )
    protected = [
        gas.molar_mass,
        gas.partitioning,
        environment.temperature,
        environment.pressure,
        environment.saturation_ratio,
        particles.volume,
    ]
    for box in particles.boxes:
        protected.extend(
            (
                box.weight,
                box.role,
                box.row_ids,
                box.allocation,
                box.rng,
                *box.packet.values(),
            )
        )
    if any(np.shares_memory(gas.concentration, other) for other in protected):
        raise ValueError(
            "statistical source gas must not alias protected state"
        )
    return _get_formation_rates(
        strategy,
        precursor,
        gas,
        environment,
        domain_only=domain_only,
        defer_saturation=defer_saturation,
        defer_precursor=defer_precursor,
    )


@unqualified
def _get_formation_rates(
    strategy,
    precursor,
    gas,
    environment,
    *,
    domain_only,
    defer_saturation,
    defer_precursor,
):
    """Check the formation-law domain and optionally evaluate its rates.

    Args:
        strategy: Native activation or kinetic formation law.
        precursor: Full gas column for the rate-limiting precursor.
        gas: Current gas inventory and molar masses.
        environment: Current box temperatures and saturation ratios.
        domain_only: Skip rate arithmetic when it will run on the device.
        defer_saturation: Check derived ratios only at the actual gate.
        defer_precursor: Defer the interval only for retained gas during
            CPU continuation checks.

    Returns:
        Potential rates in m⁻³ s⁻¹, or zeros for domain-only admission.
    """
    domain = strategy.validity_domain
    if domain_only and defer_saturation:
        domain = replace(domain, saturation=None)
    rates = np.zeros(gas.n_boxes)
    for index in range(gas.n_boxes):
        forcing = dict(
            precursor_mass_concentration=float(
                gas.concentration[index, precursor]
            ),
            precursor_molar_mass=float(gas.molar_mass[precursor]),
            temperature=float(environment.temperature[index]),
            saturation=(
                float(environment.saturation_ratio[index, precursor])
                if domain.saturation is not None
                else None
            ),
        )
        if domain_only:
            from particula.dynamics.nucleation.nucleation_strategies import (
                _preflight_rate_inputs,
                _validate_rate_domain,
            )

            concentration, temperature, saturation = _preflight_rate_inputs(
                domain, **forcing
            )
            if (
                concentration
                and strategy.coefficient
                and strategy.survival_factor
            ):
                _validate_rate_domain(
                    domain,
                    None if defer_precursor else concentration,
                    temperature,
                    saturation,
                )
        else:
            rates[index] = strategy.potential_rate(**forcing)
    return rates


def get_statistical_nucleation_rate(
    process, aerosol, *, defer_saturation=False
):
    """Read the precursor-dependent potential formation rate for every box.

    Args:
        process: Configured native Nucleation runnable.
        aerosol: Statistical particles, gas and physical forcing.
        defer_saturation: Only validate inputs for a zero-duration sequence
            with a derived gate. No rate is needed in that case.

    Returns:
        Potential rates (m⁻³ s⁻¹), before inventory limitation.
    """
    if aerosol.fields.specs:
        raise NotImplementedError(
            "statistical sources have no extension-field initialization"
        )
    return validate_statistical_source(
        process,
        aerosol.particles,
        aerosol.gas,
        aerosol.environment,
        domain_only=defer_saturation,
        defer_saturation=defer_saturation,
    )


def get_depleted_source_gas(gas, removal):
    """Calculate remaining gas concentration before updating the inventory.

    Args:
        gas: Initial gas inventory (kg/m³).
        removal: Species concentrations consumed by admitted events (kg/m³).

    Returns:
        Finite, nonnegative candidate concentrations in full gas order.

    Raises:
        ValueError: A gas debit is unrepresentable to within 0.01% of the
            admitted amount. Increasing the source interval can resolve a
            small debit against a large gas inventory.
    """
    remaining = gas.concentration - removal
    if (
        not np.isfinite(remaining).all()
        or np.any(remaining < 0)
        or np.any(
            np.abs((gas.concentration - remaining) - removal)
            > SOURCE_GAS_DEBIT_RTOL * removal
        )
    ):
        raise ValueError("source gas debit is outside representable inventory")
    return remaining


def execute_statistical_nucleation(
    process,
    aerosol,
    time_step,
    sub_steps,
    context,
    time,
    *,
    defer_saturation=False,
):
    """Advance gas-limited formation and publish one atomic substep at a time.

    Args:
        process: Configured Nucleation runnable.
        aerosol: Native statistical particle, gas and environment state.
        time_step: Total duration in seconds.
        sub_steps: Number of equal time intervals.
        context: Optional CPU batch context, validated for box alignment.
        time: Absolute start time in seconds.
        defer_saturation: Skip a sequence's derived gate only at zero duration.

    Returns:
        The aerosol with actual gas debit and source multiplicity committed.
    """
    from particula.execution import CPUExecutionContext

    validate_time(time)
    duration = _cpu_batch.duration(time_step, sub_steps)
    if sub_steps > process._maximum_sub_steps:
        raise ValueError("too many nucleation sub_steps")
    if context is not None:
        if not isinstance(context, CPUExecutionContext):
            raise TypeError("context must be CPUExecutionContext")
        context._begin(aerosol.particles.n_boxes)
    particles, gas = aerosol.particles, aerosol.gas
    boxes = particles.n_boxes
    total = StatisticalSourceLedger(
        np.zeros(boxes),
        np.zeros((boxes, particles.n_species)),
        np.zeros(boxes),
        np.zeros(boxes),
    )
    for _ in range(sub_steps):
        rate = get_statistical_nucleation_rate(
            process,
            aerosol,
            defer_saturation=duration == 0 and defer_saturation,
        )
        if duration == 0:
            process.last_statistical_source = total
            return aerosol
        demand, diagnostic = finalize_particle_source(
            PotentialEventData(rate, duration),
            process.source_config.strategy.injection_composition,
            gas,
        )
        number = diagnostic.gas_admitted_event_count * particles.volume
        dry = get_nucleation_source_mass(
            particles.n_species,
            gas,
            process.source_config.species_map,
            demand.per_event_mass,
        )
        counts, mass, charges = get_source_inputs(
            particles,
            number,
            np.r_[dry, 0.0],
            process.commit_config.source_charge,
            process.commit_config.maximum_slot_weight,
        )
        if np.any((diagnostic.gas_admitted_event_count > 0) & (counts == 0)):
            raise ValueError("represented statistical birth count underflowed")
        delta = get_source_ledger(counts, mass, charges)
        with np.errstate(over="raise", invalid="raise"):
            cumulative = StatisticalSourceLedger(
                total.number + delta.number,
                total.species_mass + delta.species_mass,
                total.water_mass + delta.water_mass,
                total.charge + delta.charge,
            )
        remaining = get_depleted_source_gas(gas, demand.gas_mass_removed)
        layout = StatisticalSourceLayout.from_particles(particles)
        _bind_cycle_clocks(aerosol, layout, "source")
        staged = _admit_points(
            layout,
            counts,
            mass,
            charges,
            process.commit_config.maximum_slot_weight,
        )
        result = layout.restore(*staged, elapsed=duration)
        gas.concentration[:] = remaining
        particles.boxes = result.boxes
        total = cumulative
        process.last_statistical_source = total
    return aerosol
