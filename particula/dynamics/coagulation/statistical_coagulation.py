"""Continuous-time coagulation of statistical-particle shape cohorts."""

from copy import deepcopy
from dataclasses import dataclass
from math import isqrt
from numbers import Integral

import numpy as np

from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
    _get_initial_cloud_allocation,
    _get_shape_packet,
    _refine_flanks,
)
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)

DEFAULT_MAX_EVENTS = 4096
DEFAULT_MAX_PAIR_EVALUATIONS = 1_048_576
DEBIT_RELATIVE_TOLERANCE = 1e-10
_UINT64_MAX = (1 << 64) - 1


def get_statistical_ticket(key, counter):
    """Return a reproducible open-unit-interval ticket from a box RNG stream.

    Args:
        key: Unsigned 64-bit key derived from the root seed and box ID.
        counter: Number of previously consumed random tickets.

    Returns:
        Uniform midpoint of a 52-bit interval, using SplitMix64 arithmetic.
    """
    if counter >= _UINT64_MAX:
        raise OverflowError("statistical coagulation RNG counter exhausted")
    word = (int(key) + (int(counter) + 1) * 0x9E3779B97F4A7C15) & _UINT64_MAX
    word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MAX
    word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & _UINT64_MAX
    return (((word ^ (word >> 31)) >> 12) + 0.5) * 2.0**-52


def get_max_statistical_cohorts(pair_budget):
    """Return the largest cohort count whose unordered pairs fit the budget.

    Args:
        pair_budget: Maximum inclusive upper-triangle entries (with diagonal).

    Returns:
        Largest integer S satisfying S(S + 1)/2 ≤ pair_budget.
    """
    return (isqrt(8 * int(pair_budget) + 1) - 1) // 2


def validate_statistical_cohorts(shape, intervals, pair_budget):
    """Check the number of requested shape cohorts before refining any flanks.

    Args:
        shape: Decoded mass packet prior to subdivision.
        intervals: Requested minimum subdivisions per original flank.
        pair_budget: Maximum active unordered pairs in one race.

    Raises:
        OverflowError: If the physical workspace would exceed the budget.
    """
    point = (shape["node_count"] == 0).any(axis=1)
    refined = int(np.count_nonzero(point))
    # Integer ceiling division also handles a request larger than int64.
    for resolution in shape["resolution"][~point]:
        refined += 1 + (int(intervals) - 1) // int(resolution)
    if refined > get_max_statistical_cohorts(pair_budget):
        raise OverflowError(
            "statistical coagulation pair budget exceeded at binding"
        )


def _daughter_rows(box, old_rows, daughter_mass, capacity, buffer, wet_mean):
    """Place daughter subgroups in buffer rows and promote overflow.

    Args:
        box: Source box with row IDs, roles and source weights.
        old_rows: Occupied original row indices in increasing order.
        daughter_mass: Wet mass per daughter (kg) in stable cohort order.
        capacity: Core row capacity.
        buffer: Auxiliary row capacity.
        wet_mean: Mean wet mass per member for each surviving original row (kg).

    Returns:
        Destination row of each daughter, and the IDs, roles and source
        weights of all output rows. Overflow subgroups retain their mass and
        charge within the closest available core row in log wet mass.
    """
    row_ids = list(box.row_ids[old_rows])
    role = list(box.role[old_rows])
    weight = list(box.weight[old_rows])
    centers = list(wet_mean)
    destination = []
    next_id = max(map(int, box.row_ids), default=-1) + 1
    available_buffer = buffer - np.count_nonzero(role)
    available_core = capacity - (len(role) - np.count_nonzero(role))
    for wet_mass in daughter_mass:
        if available_buffer or available_core:
            if next_id > np.iinfo(np.int64).max:
                raise OverflowError("statistical daughter row ID exhausted")
            destination.append(len(row_ids))
            row_ids.append(next_id)
            next_id += 1
            if available_buffer:
                role.append(1)
                available_buffer -= 1
            else:
                role.append(0)
                available_core -= 1
            weight.append(1.0)
            centers.append(wet_mass)
        else:
            core = np.flatnonzero(np.asarray(role) == 0)
            nearest = np.argmin(
                abs(np.log(np.asarray(centers)[core]) - np.log(wet_mass))
            )
            destination.append(core[nearest])
    return (
        np.asarray(destination, dtype=int),
        np.asarray(row_ids, dtype=np.int64),
        np.asarray(role, dtype=np.uint8),
        np.asarray(weight, dtype=float),
    )


@dataclass
class StatisticalCoagulationLayout:
    """Detached shape geometry for native and device collision samplers."""

    template: StatisticalParticleData
    packets: tuple

    @classmethod
    def from_particles(
        cls,
        particles,
        *,
        flank_intervals=1,
        pair_budget=DEFAULT_MAX_PAIR_EVALUATIONS,
    ):
        """Bind one physical quadrature cohort per oriented mass flank.

        Args:
            particles: Native statistical population containing all live roles.
            flank_intervals: Minimum equal-number subdivisions per fitted flank.
            pair_budget: Maximum unordered pairs admitted before refinement.

        Returns:
            Independent packet geometry; each subgroup retains its joint
            composition, charge and finite represented count.
        """
        template = particles.copy()
        template.validate_representation()
        shapes = tuple(
            _get_condensation_shape(box.packet) for box in template.boxes
        )
        for packet in shapes:
            validate_statistical_cohorts(packet, flank_intervals, pair_budget)
        return cls(
            template,
            tuple(_refine_flanks(packet, flank_intervals) for packet in shapes),
        )

    def box_arrays(self, index):
        """Return a detached physical state for each shape cohort in one box.

        Args:
            index: Positional box index.

        Returns:
            Member masses (kg, dry species followed by water), physical
            multiplicities, signed elementary charges and subgroup indices.
            A cohort's member mass is the integral mean over its flank.
        """
        packet = self.packets[index]
        group = packet["edge_group"]
        node_count = packet["node_count"]
        relative_count = node_count.sum(1)
        mass = (
            packet["node_mass"]
            * (node_count / relative_count[:, None])[:, :, None]
        ).sum(1)
        count = (
            relative_count
            * self.template.boxes[index].weight[packet["row"][group]]
        )
        return mass, count, packet["charge"][group].copy(), group.copy()

    def restore_box(
        self, index, member_mass, count, charge, origin, *, elapsed
    ):
        """Recover the surviving shapes and add positive-weight point daughters.

        Args:
            index: Positional box index.
            member_mass: Cohort masses (kg/member) with water last.
            count: Physical multiplicities after the accepted events.
            charge: Signed elementary charges per cohort member.
            origin: Original edge index, or minus one for a daughter.
            elapsed: Accepted elapsed seconds since binding.

        Returns:
            An owned statistical box. Parent flanks lose a proportional
            share of their count; their geometry is retained. A daughter
            occupies a distinct charge and composition subgroup. Row
            promotion changes its storage location without averaging species.
        """
        box = deepcopy(self.template.boxes[index])
        new_clock = box.clock + elapsed
        if not np.isfinite(new_clock) or (
            elapsed > 0 and new_clock == box.clock
        ):
            raise ValueError("statistical coagulation clock cannot advance")
        box.clock = new_clock
        live = count > 0
        count, origin = count[live], origin[live]
        member_mass, charge = member_mass[live], charge[live]
        parent = origin >= 0
        packet = self.packets[index]
        initial_count = (
            packet["node_count"].sum(1)
            * box.weight[packet["row"][packet["edge_group"]]]
        )
        if np.array_equal(
            origin, np.arange(len(initial_count))
        ) and np.array_equal(count, initial_count):
            return box
        source = origin[parent]
        original_group = packet["edge_group"][source]
        source_row = packet["row"][original_group]
        old_rows, parent_row = np.unique(source_row, return_inverse=True)
        parent_count = count[parent]
        wet_mass = member_mass.sum(1)
        wet_mean = np.bincount(
            parent_row, weights=parent_count * wet_mass[parent]
        ) / np.bincount(parent_row, weights=parent_count)
        daughter_rows, row_ids, roles, weights = _daughter_rows(
            box,
            old_rows,
            wet_mass[~parent],
            self.template.capacity,
            self.template.buffer_capacity,
            wet_mean,
        )
        rows = np.empty(len(count), dtype=int)
        rows[parent], rows[~parent] = parent_row, daughter_rows
        # Keep subgroups distinct even when they occupy the same physical row.
        subgroup = np.empty(len(count), dtype=int)
        subgroup[parent] = original_group
        subgroup[~parent] = len(packet["row"]) + np.arange(len(daughter_rows))
        labels, first, edge_group = np.unique(
            np.column_stack((rows, subgroup)),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        masses = np.zeros((len(count), 2, member_mass.shape[1]))
        relative_count = np.zeros((len(count), 2))
        draws = np.ones(len(count), dtype=int)
        resolution = np.ones(len(count), dtype=int)
        masses[parent] = packet["node_mass"][source]
        fractions = packet["node_count"][source]
        relative_count[parent] = fractions / fractions.sum(1)[:, None]
        masses[~parent, 1] = member_mass[~parent]
        relative_count[~parent, 1] = 1
        relative_count *= (count / weights[rows])[:, None]
        draws[parent], resolution[parent] = (
            packet["draws"][source],
            packet["resolution"][source],
        )
        if not packet["controller"]:
            box.allocation[0] = _get_initial_cloud_allocation(
                packet, box.weight
            )
        box.packet = _get_shape_packet(
            packet["registry"],
            packet["rho"],
            labels[:, 0],
            charge[first],
            edge_group,
            masses,
            relative_count,
            draws,
            resolution=resolution,
            controller=True,
        )
        box.weight, box.role, box.row_ids = weights, roles, row_ids
        box.validate(
            self.template.n_species,
            self.template.capacity,
            self.template.buffer_capacity,
        )
        return box


def _get_pair_race(
    strategy, state, density, temperature, pressure, volume, pair_budget
):
    """Calculate the physical loss and stochastic batch propensity of each pair.

    Args:
        strategy: Native particle-resolved coagulation kernel strategy.
        state: Wet member masses (kg), counts, integer charges and strata.
        density: Wet material densities (kg/m³).
        temperature: Air temperature (K).
        pressure: Air pressure (Pa).
        volume: Represented physical volume (m³).
        pair_budget: Maximum unordered pairs that can be evaluated per race.

    Returns:
        Upper-triangle pair indices, multiplicity per event and event rates
        (s⁻¹). Within a subgroup of count N the ordered-pair correction is
        max(1 − 1/N, 0), applied before splitting among its shape cohorts.
    """
    from particula.dynamics.coagulation.statistical_kernel import (
        get_statistical_kernel,
    )

    mass, count, charge, subgroup = state
    size = len(count)
    if count.sum() <= 1 or size == 0:
        empty = np.empty(0, dtype=int)
        return empty, empty, np.empty(0), np.empty(0)
    if size * (size + 1) // 2 > pair_budget:
        raise ValueError(
            "statistical coagulation pair evaluation budget exceeded"
        )
    _, group_index = np.unique(subgroup, return_inverse=True)
    group_count = np.bincount(group_index, weights=count)
    kernel = get_statistical_kernel(
        strategy,
        mass,
        density,
        charge,
        temperature,
        pressure,
        excluded_groups=np.where(
            group_count[group_index] <= 1, group_index, -1
        ),
    )
    if (
        kernel.shape != (size, size)
        or not np.isfinite(kernel).all()
        or np.any(kernel < 0)
        or not np.allclose(kernel, kernel.T, rtol=2e-12, atol=0)
    ):
        raise ValueError(
            "pair kernels must be finite, nonnegative and symmetric"
        )
    first, second = np.triu_indices(size)
    diagonal = first == second
    same = subgroup[first] == subgroup[second]
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        pairs = count[first] * count[second]
        represented = group_count[group_index[first[same]]]
        pairs[same] *= np.maximum(0, represented - 1) / represented
        pairs[diagonal] *= 0.5
        # Fractional ensembles transfer only the available physical measure.
        # Dividing the rate by the transferred amount preserves the expected
        # loss of physical number K * pairs / V per unit time.
        amount = np.minimum(1.0, np.minimum(count[first], count[second]))
        amount[diagonal] = np.minimum(1.0, count[first[diagonal]] / 2)
        hazard = (kernel[first, second] * pairs / volume) / amount
    return first, second, amount, hazard


def _advance_box(process, layout, index, duration, temperature, pressure):
    """Advance a detached physical box with ordered exponential waiting times.

    Args:
        process: Coagulation runnable with pair and event work limits.
        layout: Bound statistical shape and source box IDs.
        index: Physical box index.
        duration: Accepted substep interval (s).
        temperature: Box temperature (K).
        pressure: Box pressure (Pa).

    Returns:
        Updated statistical box and RNG continuation after a complete substep.
        A budget failure leaves the source population untouched.
    """
    mass, count, charge, subgroup = layout.box_arrays(index)
    origin = np.arange(len(count), dtype=int)
    box = layout.template.boxes[index]
    key = int(
        np.random.SeedSequence(
            [int(box.rng[0]), layout.template.box_ids[index]]
        ).generate_state(1, dtype=np.uint64)[0]
    )
    counter = int(box.rng[1])
    volume = layout.template.volume[index]
    density = np.r_[layout.template.density, 1000.0]
    elapsed = 0.0
    events = 0
    while elapsed < duration:
        first, second, amount, hazard = _get_pair_race(
            process.coagulation_strategy,
            (mass, count, charge, subgroup),
            density,
            temperature,
            pressure,
            volume,
            process.statistical_max_pair_evaluations,
        )
        cumulative = np.cumsum(hazard)
        total = cumulative[-1] if cumulative.size else 0.0
        if not np.isfinite(total):
            raise ValueError("nonfinite statistical collision frequency")
        if total == 0:
            break
        wait = -np.log1p(-get_statistical_ticket(key, counter)) / total
        counter += 1
        if wait > duration - elapsed:
            break
        if wait <= 0 or elapsed + wait == elapsed:
            raise FloatingPointError(
                "statistical collision time below representable precision"
            )
        if events >= process.statistical_max_events:
            raise RuntimeError("statistical coagulation event budget exhausted")
        ticket = get_statistical_ticket(key, counter)
        counter += 1
        threshold = min(ticket * total, np.nextafter(total, 0))
        selected = np.searchsorted(cumulative, threshold, side="right")
        left, right = first[selected], second[selected]
        transferred = amount[selected]
        with np.errstate(over="raise", invalid="raise"):
            daughter_mass = mass[left] + mass[right]
        daughter_charge = int(charge[left]) + int(charge[right])
        if (
            not np.iinfo(np.int64).min
            <= daughter_charge
            <= np.iinfo(np.int64).max
        ):
            raise OverflowError("statistical daughter charge outside int64")
        for parent in (left, right):
            old_count = count[parent]
            updated_count = old_count - transferred
            # Measure roundoff against the transfer, including both debits
            # of a self-pair. The parent population can be much larger.
            actual = old_count - updated_count
            if (
                actual <= 0
                or abs(actual - transferred)
                > DEBIT_RELATIVE_TOLERANCE * transferred
                or updated_count < 0
            ):
                raise ValueError(
                    "statistical multiplicity cannot represent parent debit"
                )
            count[parent] = updated_count
        live = count > 0
        next_group = int(subgroup.max()) + 1
        mass = np.vstack((mass[live], daughter_mass))
        count = np.append(count[live], transferred)
        charge = np.append(charge[live], daughter_charge)
        subgroup = np.append(subgroup[live], next_group)
        origin = np.append(origin[live], -1)
        elapsed += wait
        events += 1
    result = layout.restore_box(
        index, mass, count, charge, origin, elapsed=duration
    )
    result.rng[1] = counter
    return result


def _validate_inputs(process, aerosol):
    """Check the statistical kernel, physical forcing and numerical work limits.

    Args:
        process: Configured native coagulation runnable.
        aerosol: Statistical aerosol supplying all box volumes and environments.
    """
    from particula.aerosol_validation import validate_aerosol_structure
    from particula.dynamics.coagulation.statistical_kernel import (
        validate_statistical_kernel_strategy,
    )

    validate_aerosol_structure(
        aerosol.particles, aerosol.gas, aerosol.environment
    )
    validate_statistical_kernel_strategy(process.coagulation_strategy)
    if aerosol.fields.specs:
        raise NotImplementedError(
            "statistical coagulation has no extension-field projection"
        )
    if any(
        not np.isfinite(values).all() or np.any(values <= 0)
        for values in (
            aerosol.environment.temperature,
            aerosol.environment.pressure,
        )
    ):
        raise ValueError(
            "coagulation requires positive finite temperature and pressure"
        )
    for label in (
        "statistical_flank_intervals",
        "statistical_max_events",
        "statistical_max_pair_evaluations",
    ):
        value = getattr(process, label)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(f"{label} must be a positive integer")


def execute_statistical_coagulation(
    process, aerosol, time_step, sub_steps, context, time
):
    """Advance all statistical boxes atomically per completed CPU substep.

    Args:
        process: Configured coagulation runnable.
        aerosol: Native aerosol. Every box commits together.
        time_step: Full interval in seconds.
        sub_steps: Equal subdivisions of the full interval.
        context: Optional CPU batch context. Stable box IDs and checkpointed
            box RNG state own the coagulation tickets.
        time: Initial physical time in seconds.

    Returns:
        The original aerosol with updated statistical box state.
    """
    from particula import _cpu_batch
    from particula.box_process import validate_time
    from particula.execution import CPUExecutionContext

    validate_time(time)
    duration = _cpu_batch.duration(time_step, sub_steps)
    _validate_inputs(process, aerosol)
    if context is not None:
        if not isinstance(context, CPUExecutionContext):
            raise TypeError("context must be CPUExecutionContext")
        context._begin(aerosol.particles.n_boxes)
    if duration == 0:
        return aerosol
    for _ in range(sub_steps):
        layout = StatisticalCoagulationLayout.from_particles(
            aerosol.particles,
            flank_intervals=process.statistical_flank_intervals,
            pair_budget=process.statistical_max_pair_evaluations,
        )
        boxes = tuple(
            _advance_box(
                process,
                layout,
                index,
                duration,
                aerosol.environment.temperature[index],
                aerosol.environment.pressure[index],
            )
            for index in range(aerosol.particles.n_boxes)
        )
        aerosol.particles.boxes = boxes
    return aerosol


def get_statistical_coagulation_rate(process, aerosol):
    """Return expected net physical number change (m⁻³ s⁻¹), one value per box.

    Args:
        process: Configured coagulation runnable.
        aerosol: Native statistical aerosol. Rate evaluation draws no tickets
            and leaves its continuation and storage unmodified.

    Returns:
        Negative physical collision frequency per unit air volume for each box.
    """
    _validate_inputs(process, aerosol)
    layout = StatisticalCoagulationLayout.from_particles(
        aerosol.particles,
        flank_intervals=process.statistical_flank_intervals,
        pair_budget=process.statistical_max_pair_evaluations,
    )
    rates = np.zeros(aerosol.particles.n_boxes)
    density = np.r_[layout.template.density, 1000.0]
    for index, volume in enumerate(aerosol.particles.volume):
        _, _, amount, hazard = _get_pair_race(
            process.coagulation_strategy,
            layout.box_arrays(index),
            density,
            aerosol.environment.temperature[index],
            aerosol.environment.pressure[index],
            volume,
            process.statistical_max_pair_evaluations,
        )
        rates[index] = -(amount @ hazard) / volume
    return rates
