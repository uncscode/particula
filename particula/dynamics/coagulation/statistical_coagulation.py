"""Continuous-time coagulation of statistical-particle shape cohorts."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt, nextafter
from numbers import Integral

import numpy as np

from particula._citation_guard import unqualified
from particula.dynamics.coagulation._optimized_cpu import (
    brownian_kernel_optimized,
    brownian_kernel_row_from_transport,
    charged_kernel_matrix_optimized,
    charged_kernel_row_from_transport,
    is_qualified_charged_particle,
    validate_algorithm_mode,
)
from particula.dynamics.coagulation.brownian_kernel import (
    _brownian_diffusivity,
    _g_collection_term,
    _mean_free_path_l,
)
from particula.dynamics.coagulation.statistical_kernel import (
    _get_weighted_rates,
)
from particula.particles._statistical.condensation_shape import (
    _get_condensation_shape,
    _get_initial_cloud_allocation,
    _get_shape_packet,
    _refine_flanks,
)
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT
from particula.particles.statistical_exchange import _get_rebuilt_origins
from particula.particles.statistical_particle_data import (
    StatisticalParticleData,
)
from particula.runnable import _bind_cycle_clocks, _cycle_clock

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


def validate_statistical_cohorts(
    shape, intervals, pair_budget, *, max_cohorts=None
):
    """Check the number of requested shape cohorts before refining any flanks.

    Args:
        shape: Decoded mass packet prior to subdivision.
        intervals: Requested minimum subdivisions per original flank.
        pair_budget: Maximum active unordered pairs in a full pair race.
        max_cohorts: Optional linear workspace limit for size-first sampling.

    Raises:
        OverflowError: If the physical workspace would exceed the budget.
    """
    point = (shape["node_count"] == 0).any(axis=1)
    refined = int(np.count_nonzero(point))
    # Integer ceiling division also handles a request larger than int64.
    for resolution in shape["resolution"][~point]:
        refined += 1 + (int(intervals) - 1) // int(resolution)
    if max_cohorts is not None:
        if refined > max_cohorts:
            raise OverflowError(
                "statistical size-first cohort workspace exceeded"
            )
    elif refined > get_max_statistical_cohorts(pair_budget):
        raise OverflowError(
            "statistical coagulation pair budget exceeded at binding"
        )


def _parent_wet_means(rows, count, wet_mass):
    """Return count-weighted kg per member for occupied parent rows."""
    number, count_exp = np.frexp(count)
    mass, mass_exp = np.frexp(wet_mass)

    def scaled_sum(fraction, exponent):
        # Scale each row by its largest power of two. The leading term
        # survives even when all unscaled count-mass products round to zero.
        shift = np.full(rows.max(initial=-1) + 1, exponent.min(initial=0))
        np.maximum.at(shift, rows, exponent)
        with np.errstate(under="ignore"):
            terms = np.ldexp(fraction, exponent - shift[rows])
        return np.bincount(rows, weights=terms), shift

    total, count_shift = scaled_sum(number, count_exp)
    inventory, mass_shift = scaled_sum(number * mass, count_exp + mass_exp)
    # Separate rounding of the sums can put the quotient just above
    # float64's upper limit. A weighted mean cannot exceed its inputs.
    with np.errstate(over="ignore", under="ignore"):
        mean = np.ldexp(inventory / total, mass_shift - count_shift)
    if np.isinf(mean).any():
        largest = np.zeros_like(mean)
        np.maximum.at(largest, rows, wet_mass)
        mean = np.minimum(mean, largest)
    return mean


def _cohort_scale_limits(masses, counts, density):
    """Bound row weights for cohort counts, materials and dry moments."""
    tiny = MIN_POSITIVE_COUNT
    # Stored inventories are count * member mass / row weight. Divide
    # by tiny first to preserve small products. Split counts above one
    # to avoid overflowing the scale. Water is a separate material.
    smallest = masses.min(axis=1, where=masses > 0, initial=1.0)
    dry = masses[:, :-1]
    with np.errstate(over="ignore", under="ignore"):
        scale = np.minimum(counts, 1.0) / tiny
        large = np.maximum(counts, 1.0)
        limit = scale * smallest * large
        volume = dry @ (1 / density)
        diameter = np.cbrt(6 / np.pi * volume)
        moment_limit = scale * (dry.sum(axis=1) * diameter) * large * 2
    # A moment of at least half the smallest normal number still
    # rounds within one relative float64 epsilon. A zero per-member
    # moment (including water-only cohorts) cannot benefit from scaling.
    upper = np.where(moment_limit > 0, np.minimum(limit, moment_limit), limit)
    return upper, diameter


def _scale_receiving_rows(
    weights, rows, daughter_rows, count, wet_mass, limits, diameter
):
    """Adjust source weights in place before storing daughter counts."""
    receiving = np.zeros(len(weights), dtype=bool)
    receiving[daughter_rows] = True
    weights[receiving] = np.maximum(1.0, weights[receiving])
    # Either a parent or a daughter can be the smallest cohort.
    trace = receiving & (limits < weights)
    if not trace.any():
        return

    # Bound relative counts and dry mass times diameter by 1/tiny.
    # Each active endpoint holds more than a quarter of its flank count.
    # Its volume is at most four times the mean, so twice the cohort
    # diameter bounds both endpoints. Reserve space for the mass itself
    # when diameters are below one metre.
    tiny = MIN_POSITIVE_COUNT
    factor = np.maximum(1.0, 2 * diameter)
    with np.errstate(over="ignore", under="ignore"):
        # Scale the larger operand first. Neither the unscaled product
        # nor the sum of physical counts needs to fit in float64.
        scaled = np.maximum(count, wet_mass) * (tiny * factor)
        count_floor = np.bincount(
            rows, weights=count * tiny, minlength=len(weights)
        )
        mass_floor = np.bincount(
            rows,
            weights=scaled * np.minimum(count, wet_mass),
            minlength=len(weights),
        )
        floor = np.maximum(count_floor[trace], mass_floor[trace])
    # Use the largest binary scale that protects small terms. If that
    # would overflow a row, round the required lower bound upward.
    upper = np.maximum(tiny, limits[trace])
    preferred = np.ldexp(1.0, np.frexp(upper)[1] - 1)
    lower = np.maximum(preferred, floor)
    fraction, exponent = np.frexp(lower)
    power = exponent - (fraction == 0.5)
    # If even the lower bound exceeds the current scale, retain it
    # and let packet validation enforce representability.
    fits = (lower <= weights[trace]) & (power < np.finfo(float).maxexp)
    dest = np.flatnonzero(trace)[fits]
    weights[dest] = np.minimum(weights[dest], np.ldexp(1.0, power[fits]))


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


@contextmanager
def _check_shape_arithmetic():
    """Reject unrepresentable counts or inventories before publishing a box."""
    with np.errstate(over="raise", invalid="raise"):
        try:
            yield
        except FloatingPointError as exc:
            raise ValueError("invalid statistical shape fields") from exc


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
        max_cohorts=None,
        max_ranks=1,
    ):
        """Bind one physical quadrature cohort per oriented mass flank.

        Args:
            particles: Native statistical population containing all live roles.
            flank_intervals: Minimum equal-number subdivisions per fitted flank.
            pair_budget: Maximum unordered pairs admitted before refinement.
            max_cohorts: Optional linear limit in place of the full-pair bound.
            max_ranks: Maximum fitted chemistry ranks per subgroup. Use None
                to preserve all ranks during passive population loss.

        Returns:
            Independent packet geometry; each subgroup retains its joint
            composition, charge and finite represented count.
        """
        template = particles.copy()
        template.validate_representation()
        shapes = tuple(
            _get_condensation_shape(box.packet, max_ranks=max_ranks)
            for box in template.boxes
        )
        for packet in shapes:
            validate_statistical_cohorts(
                packet, flank_intervals, pair_budget, max_cohorts=max_cohorts
            )
        return cls(
            template,
            tuple(
                _refine_flanks(packet, flank_intervals, row_weights=box.weight)
                for packet, box in zip(shapes, template.boxes, strict=True)
            ),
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

    def _restored_clock(self, index, clock, elapsed):
        """Use the split endpoint or advance the native collision clock."""
        endpoint = _cycle_clock(self, index, elapsed)
        if endpoint is not None:
            return endpoint
        updated = clock + elapsed
        if not np.isfinite(updated) or (elapsed > 0 and updated == clock):
            raise ValueError("statistical coagulation clock cannot advance")
        return updated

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
        box.clock = self._restored_clock(index, box.clock, elapsed)
        live = count > 0
        count, origin = count[live], origin[live]
        member_mass, charge = member_mass[live], charge[live]
        parent = origin >= 0
        packet = self.packets[index]
        initial_weight = box.weight[packet["row"][packet["edge_group"]]]
        initial_count = packet["node_count"].sum(1) * initial_weight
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
        wet_mean = _parent_wet_means(parent_row, parent_count, wet_mass[parent])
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
        upper, diameter = _cohort_scale_limits(
            member_mass, count, packet["rho"]
        )
        limits = np.full_like(weights, np.inf)
        np.minimum.at(limits, rows, upper)
        # Validated linear flanks allow a share just below one third.
        # Reserve four times the floor for the total so a rounded binary
        # weight cannot push the smaller endpoint below the floor.
        split_parent = packet["node_count"][source].all(axis=1)
        with np.errstate(over="ignore"):
            split_limit = parent_count[split_parent] / (4 * MIN_POSITIVE_COUNT)
        np.minimum.at(
            limits, parent_row[split_parent], np.maximum(1.0, split_limit)
        )
        _scale_receiving_rows(
            weights, rows, daughter_rows, count, wet_mass, limits, diameter
        )
        # A split just below twice the physical minimum cannot move to
        # unity. For an unchanged split, try its original weight above
        # half first. Lowering it can overflow other counts or cached mass.
        near_minimum = parent_count < 2 * MIN_POSITIVE_COUNT
        edges = source[near_minimum]
        dest = parent_row[near_minimum]
        split = split_parent[near_minimum]
        constrained = split & (initial_weight[edges] < 1)
        keep = (
            constrained
            & (weights[dest] == 1)
            & (initial_weight[edges] > 0.5)
            & (parent_count[near_minimum] == initial_count[edges])
        )
        weights[dest[keep]] = initial_weight[edges[keep]]
        # Every cohort on a retained row, including daughters, must still
        # round-trip exactly. Packet validation checks the rebuilt caches.
        with np.errstate(over="ignore", under="ignore"):
            relative = count / weights[rows]
            rescale = rows[relative * weights[rows] != count]
        if rescale.size or constrained.any():
            # Move toward unity to the adjacent power of two. This makes
            # the round trip exact without amplifying large relative counts
            # at small weights or shrinking tiny ones at large weights.
            scale = weights[rescale]
            exponent = np.frexp(scale)[1] - (scale >= 1)
            weights[rescale] = np.ldexp(1.0, exponent)
            # Two endpoints can each round to the physical minimum while
            # their total rounds just below twice that minimum. A half-unit
            # scale preserves this split when a row would move to unity.
            weights[dest[constrained & (weights[dest] == 1)]] = 0.5
            with _check_shape_arithmetic():
                relative = count / weights[rows]
        relative_count = np.zeros((len(count), 2))
        draws = np.ones(len(count), dtype=packet["draws"].dtype)
        resolution = np.ones(len(count), dtype=int)
        masses[parent] = packet["node_mass"][source]
        # Preserve untouched endpoints bitwise, including at the normal
        # count floor. Only repartition a flank if its count or scale changed.
        changed = (parent_count != initial_count[source]) | (
            weights[parent_row] != box.weight[source_row]
        )
        relative_count[parent] = packet["node_count"][source]
        flank = np.flatnonzero(parent)[changed]
        fractions = relative_count[flank]
        total = relative[flank]
        # Compute the smaller endpoint directly to avoid cancellation at
        # the floor. Subtract the larger share back to close the sum exactly.
        smaller = fractions.argmin(axis=1)
        small = total * (fractions.min(axis=1) / fractions.sum(axis=1))
        large = total - small
        # Near the lower limit, round the exact endpoint share once:
        # rounding the row division and endpoint ratio separately can move
        # a valid endpoint below the normal range (or the reverse).
        near_floor = np.minimum(total, count[flank]) <= 4 * MIN_POSITIVE_COUNT
        for k in np.flatnonzero(near_floor):
            left, right = map(Fraction, fractions[k])
            if not left or not right:
                continue  # A point has no split.
            edge = flank[k]
            weight = float(weights[rows[edge]])
            original = origin[edge]
            if count[edge] == initial_count[original]:
                # Only the row scale changed. Recover the spectator directly
                # because its rounded total can distort the endpoint ratio.
                physical = Fraction(initial_weight[original]) * min(left, right)
            else:
                physical = (
                    Fraction(count[edge]) * min(left, right) / (left + right)
                )
            share = float(physical / Fraction(weight))
            if min(float(physical), share) < MIN_POSITIVE_COUNT:
                raise ValueError(
                    "invalid statistical shape with endpoint below "
                    "MIN_POSITIVE_COUNT"
                )
            # Check the stored complement after scaling back to members.
            # If it rounds below the floor, step the larger endpoint down
            # once so the subtraction still preserves the exact total.
            # Both endpoints must pass box validation before publication.
            large[k] = total[k] - share
            stored = float(total[k] - large[k])
            if min(stored, stored * weight) < MIN_POSITIVE_COUNT:
                large[k] = nextafter(large[k], 0.0)
        relative_count[flank, 1 - smaller] = large
        relative_count[flank, smaller] = total - large
        masses[~parent, 1] = member_mass[~parent]
        relative_count[~parent, 1] = relative[~parent]
        draws[parent], resolution[parent] = (
            packet["draws"][source],
            packet["resolution"][source],
        )
        if not packet["controller"]:
            box.allocation[0] = _get_initial_cloud_allocation(
                packet, box.weight
            )
        exchange_origin = _get_rebuilt_origins(
            self.template, index, labels[:, 1]
        )
        with _check_shape_arithmetic():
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
                exchange_origin=exchange_origin,
            )
        box.weight, box.role, box.row_ids = weights, roles, row_ids
        box.validate(
            self.template.n_species,
            self.template.capacity,
            self.template.buffer_capacity,
        )
        return box


def _pairwise_components(strategy):
    """Return pairwise kernel descriptors eligible for incremental caching.

    Only un-patched built-in Brownian, charged, and additive combinations
    thereof depend strictly on the two colliding cohorts' masses, radii, and
    charges without parcel-average density coupling.
    """
    from particula.dynamics.coagulation.coagulation_strategy import (
        brownian_coagulation_strategy as bcs,
    )
    from particula.dynamics.coagulation.coagulation_strategy import (
        charged_coagulation_strategy as ccs,
    )
    from particula.dynamics.coagulation.coagulation_strategy import (
        combine_coagulation_strategy as cmb,
    )

    if "kernel" in vars(strategy):
        return None
    if type(strategy).kernel is bcs.BrownianCoagulationStrategy.kernel:
        # The incremental transport cache assumes compact spheres. Rebuild
        # full pairs from current member masses for aggregate encounters.
        if strategy.mobility_diameter is not None:
            return None
        return (("brownian", -1),)
    if type(strategy).kernel is ccs.ChargedCoagulationStrategy.kernel:
        model_id = ccs._unmodified_charged_model_id(strategy)
        if model_id is not None:
            return (("charged", model_id),)
        return None
    if type(strategy).kernel is cmb.CombineCoagulationStrategy.kernel:
        items = []
        for child in strategy.strategies:
            sub = _pairwise_components(child)
            if sub is None:
                return None
            items.extend(sub)
        return tuple(items)
    return None


class _IncrementalPairCache:
    """Cache symmetric pairwise kernels across statistical box collisions.

    Surviving cohort pairs reuse their exact kernel entries while each newly
    formed daughter computes only one row/column against surviving cohorts.
    """

    def __init__(
        self,
        components,
        density,
        temperature,
        pressure,
        radii,
        diffusivity,
        thermal_u,
        charge,
        g_sq,
        v_sq,
        mu,
        mfp,
        kt,
        kernel,
    ):
        self.components = components
        self.density = density
        self.temperature = float(temperature)
        self.pressure = float(pressure)
        self.radii = radii
        self.diffusivity = diffusivity
        self.thermal_u = thermal_u
        self.charge = charge
        self.g_sq = g_sq
        self.v_sq = v_sq
        self.mu = mu
        self.mfp = mfp
        self.kt = kt
        self.kernel = kernel

    @classmethod
    def create(  # noqa: C901
        cls, components, mass, charge, density, temperature, pressure
    ):
        """Build initial per-cohort transport and symmetric kernel matrix."""
        from particula.gas import (
            get_dynamic_viscosity,
            get_molecule_mean_free_path,
        )
        from particula.particles import (
            get_aerodynamic_mobility,
            get_cunningham_slip_correction,
            get_friction_factor,
            get_knudsen_number,
            get_mean_thermal_speed,
        )
        from particula.util.constants import BOLTZMANN_CONSTANT

        size = len(charge)
        if size == 0:
            return None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            total_mass = np.sum(mass, axis=1)
            vol = np.sum(mass / density, axis=1)
            if not (
                np.all(np.isfinite(total_mass))
                and np.all(total_mass > 0.0)
                and np.all(np.isfinite(vol))
                and np.all(vol > 0.0)
            ):
                return None
            radii = np.cbrt(vol * (3.0 / (4.0 * np.pi)))
            q_arr = np.asarray(charge, dtype=np.float64)
            temp_f = float(temperature)
            press_f = float(pressure)
            mu = float(get_dynamic_viscosity(temperature=temp_f))
            mfp = float(
                get_molecule_mean_free_path(
                    temperature=temp_f,
                    dynamic_viscosity=mu,
                    pressure=press_f,
                )
            )
            kn_p = np.asarray(
                get_knudsen_number(mean_free_path=mfp, particle_radius=radii),
                dtype=np.float64,
            )
            slip = np.asarray(
                get_cunningham_slip_correction(knudsen_number=kn_p),
                dtype=np.float64,
            )
            kt = float(BOLTZMANN_CONSTANT) * temp_f
            has_brownian = any(kind == "brownian" for kind, _ in components)
            has_charged = any(kind == "charged" for kind, _ in components)
            diffusivity = None
            thermal_u = None
            g_sq = None
            v_sq = None
            if has_charged:
                friction = np.asarray(
                    get_friction_factor(
                        particle_radius=radii,
                        dynamic_viscosity=mu,
                        slip_correction=slip,
                    ),
                    dtype=np.float64,
                )
                if not (
                    np.all(np.isfinite(friction)) and np.all(friction > 0.0)
                ):
                    return None
                diffusivity = kt / friction
                thermal_u = kt / total_mass
            if has_brownian:
                mobility = np.asarray(
                    get_aerodynamic_mobility(radii, slip, mu), dtype=np.float64
                )
                b_diff = np.asarray(
                    _brownian_diffusivity(temp_f, mobility), dtype=np.float64
                )
                v_th = np.asarray(
                    get_mean_thermal_speed(total_mass, temp_f),
                    dtype=np.float64,
                )
                mfp_p = _mean_free_path_l(b_diff, v_th)
                g_term = np.asarray(
                    _g_collection_term(mfp_p, radii), dtype=np.float64
                )
                if not (
                    np.all(np.isfinite(b_diff))
                    and np.all(np.isfinite(g_term))
                    and np.all(np.isfinite(v_th))
                ):
                    return None
                g_sq = g_term * g_term
                v_sq = v_th * v_th
                if diffusivity is None:
                    diffusivity = b_diff
            kernel = np.zeros((size, size), dtype=np.float64)
            for kind, model_id in components:
                if kind == "charged":
                    part = charged_kernel_matrix_optimized(
                        model_id, radii, total_mass, q_arr, temp_f, press_f
                    )
                    if part is None:
                        return None
                    kernel += part
                else:
                    kernel += brownian_kernel_optimized(
                        radii, diffusivity, np.sqrt(g_sq), np.sqrt(v_sq)
                    )
        if not np.isfinite(kernel).all() or np.any(kernel < 0.0):
            return None
        return cls(
            components,
            density,
            temp_f,
            press_f,
            radii,
            diffusivity,
            thermal_u,
            q_arr,
            g_sq,
            v_sq,
            mu,
            mfp,
            kt,
            kernel,
        )

    def update(self, live, daughter_mass, daughter_charge):  # noqa: C901
        """Drop exhausted parents and append one daughter row/column in O(C)."""
        from particula.particles import (
            get_aerodynamic_mobility,
            get_cunningham_slip_correction,
            get_friction_factor,
            get_knudsen_number,
            get_mean_thermal_speed,
        )

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            m_d = float(np.sum(daughter_mass))
            vol_d = float(np.sum(daughter_mass / self.density))
            if not (
                np.isfinite(m_d)
                and m_d > 0.0
                and np.isfinite(vol_d)
                and vol_d > 0.0
            ):
                return False
            r_d = float(np.cbrt(vol_d * (3.0 / (4.0 * np.pi))))
            q_d = float(daughter_charge)
            kn_d = float(
                get_knudsen_number(mean_free_path=self.mfp, particle_radius=r_d)
            )
            slip_d = float(get_cunningham_slip_correction(knudsen_number=kn_d))
            has_brownian = self.g_sq is not None
            has_charged = self.thermal_u is not None

            d_d = None
            u_d = None
            g2_d = None
            v2_d = None
            if has_charged:
                if not is_qualified_charged_particle(r_d, m_d, q_d):
                    return False
                f_d = float(
                    get_friction_factor(
                        particle_radius=r_d,
                        dynamic_viscosity=self.mu,
                        slip_correction=slip_d,
                    )
                )
                if not (np.isfinite(f_d) and f_d > 0.0):
                    return False
                d_d = self.kt / f_d
                u_d = self.kt / m_d
                if not (
                    np.isfinite(d_d)
                    and d_d > 0.0
                    and np.isfinite(u_d)
                    and u_d > 0.0
                ):
                    return False
            if has_brownian:
                mob_d = float(get_aerodynamic_mobility(r_d, slip_d, self.mu))
                bd_d = float(_brownian_diffusivity(self.temperature, mob_d))
                vt_d = float(get_mean_thermal_speed(m_d, self.temperature))
                mfp_d = float(_mean_free_path_l(bd_d, vt_d))
                g_d = float(_g_collection_term(mfp_d, r_d))
                if not (
                    np.isfinite(bd_d) and np.isfinite(g_d) and np.isfinite(vt_d)
                ):
                    return False
                g2_d = g_d * g_d
                v2_d = vt_d * vt_d
                if d_d is None:
                    d_d = bd_d

            new_r = np.append(self.radii[live], r_d)
            new_d = np.append(self.diffusivity[live], d_d)
            new_q = np.append(self.charge[live], q_d)
            new_u = (
                np.append(self.thermal_u[live], u_d) if has_charged else None
            )
            new_g2 = np.append(self.g_sq[live], g2_d) if has_brownian else None
            new_v2 = np.append(self.v_sq[live], v2_d) if has_brownian else None

            row = np.zeros(new_r.size, dtype=np.float64)
            for kind, model_id in self.components:
                if kind == "charged":
                    part = charged_kernel_row_from_transport(
                        model_id,
                        r_d,
                        d_d,
                        u_d,
                        q_d,
                        new_r,
                        new_d,
                        new_u,
                        new_q,
                        self.temperature,
                    )
                    if part is None:
                        return False
                    row += part
                else:
                    row += brownian_kernel_row_from_transport(
                        r_d, d_d, g2_d, v2_d, new_r, new_d, new_g2, new_v2
                    )
        if not np.isfinite(row).all() or np.any(row < 0.0):
            return False

        surv = int(np.count_nonzero(live))
        new_kernel = np.empty((surv + 1, surv + 1), dtype=np.float64)
        if surv:
            new_kernel[:surv, :surv] = self.kernel[np.ix_(live, live)]
            new_kernel[:surv, surv] = row[:surv]
        new_kernel[surv, :] = row

        self.radii = new_r
        self.diffusivity = new_d
        self.thermal_u = new_u
        self.charge = new_q
        self.g_sq = new_g2
        self.v_sq = new_v2
        self.kernel = new_kernel
        return True


def _pair_kernel_from_matrix(kernel, count, subgroup, pair_budget):
    """Extract upper-triangle finite-subgroup-corrected rates from a matrix."""
    size = len(count)
    if size == 0 or (count.max() <= 1 and count.sum() <= 1):
        empty = np.empty(0, dtype=int)
        return empty, empty, np.empty(0)
    if size * (size + 1) // 2 > pair_budget:
        raise ValueError(
            "statistical coagulation pair evaluation budget exceeded"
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
    _, group_index = np.unique(subgroup, return_inverse=True)
    group_count = np.bincount(group_index, weights=count)
    first, second = np.triu_indices(size)
    diagonal = first == second
    same = subgroup[first] == subgroup[second]
    pair_kernel = kernel[first, second]
    represented = group_count[group_index[first[same]]]
    pair_kernel[same] *= np.maximum(0, represented - 1) / represented
    pair_kernel[diagonal] *= 0.5
    return first, second, pair_kernel


def _get_full_pair_kernel(
    strategy,
    state,
    density,
    temperature,
    pressure,
    pair_budget,
    *,
    algorithm_mode="optimized",
):
    """Evaluate the unordered kernel with finite-subgroup and diagonal factors.

    Args:
        strategy: Native particle-resolved coagulation kernel strategy.
        state: Wet member masses (kg), counts, integer charges and strata.
        density: Wet material densities (kg/m³).
        temperature: Air temperature (K).
        pressure: Air pressure (Pa).
        pair_budget: Maximum unordered pairs that can be evaluated per race.
        algorithm_mode: Implementation mode: ``"optimized"`` (default) or
            ``"reference"``.

    Returns:
        Upper-triangle pair indices and corrected kernels (m³/s). For a
        subgroup of count N the distinct-pair factor is max(1 − 1/N, 0).
    """
    from particula.dynamics.coagulation.statistical_kernel import (
        get_statistical_kernel,
    )

    mass, count, charge, subgroup = state
    size = len(count)
    if size == 0 or (count.max() <= 1 and count.sum() <= 1):
        empty = np.empty(0, dtype=int)
        return empty, empty, np.empty(0)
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
        algorithm_mode=algorithm_mode,
    )
    return _pair_kernel_from_matrix(kernel, count, subgroup, pair_budget)


def _get_pair_race_from_kernel(
    first, second, pair_kernel, count, volume, *, max_batch_size=1
):
    """Compute packet sizes and event frequencies from pair kernels."""
    smaller_count = np.minimum(count[first], count[second])
    larger_count = np.maximum(count[first], count[second])
    diagonal = first == second
    cap = float(max_batch_size)
    amount = np.minimum(cap, smaller_count)
    amount[diagonal] = np.minimum(cap, smaller_count[diagonal] / 2)
    # Group whole encounters only. Keep the exact fractional terminal jump
    # and never split an odd integral population into half-members.
    if cap > 1:
        np.floor(amount, out=amount, where=amount >= 1)
    volume_scale = np.sqrt(volume)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        hazard = _get_weighted_rates(
            pair_kernel,
            (smaller_count / amount) / volume_scale,
            larger_count / volume_scale,
        )
    return first, second, amount, hazard


def _get_pair_race(
    strategy,
    state,
    density,
    temperature,
    pressure,
    volume,
    pair_budget,
    *,
    algorithm_mode="optimized",
    max_batch_size=1,
):
    """Return unordered pair indices, packet sizes and event frequencies (s⁻¹).

    The material kernel includes the finite-member and diagonal corrections.
    Each jump groups up to max_batch_size binary collisions. The event
    intensity includes the inverse of the packet size to preserve the
    physical number loss when a parent carries fractional multiplicity.
    """
    first, second, pair_kernel = _get_full_pair_kernel(
        strategy,
        state,
        density,
        temperature,
        pressure,
        pair_budget,
        algorithm_mode=algorithm_mode,
    )
    return _get_pair_race_from_kernel(
        first,
        second,
        pair_kernel,
        state[1],
        volume,
        max_batch_size=max_batch_size,
    )


def _debit_parents(
    count, subgroup, origin, left, right, transferred, next_group, balances
):
    """Carry inexact cohort balances across events in one detached box."""
    # Original edges have distinct origins even when they share a subgroup.
    # Each daughter has origin -1 and a fresh subgroup. Both labels survive
    # compaction, so only inexact live counts need auxiliary storage.
    parents = [(i, (origin[i], subgroup[i])) for i in (left, right)]
    error = "statistical multiplicity cannot represent parent debit"
    # A representable unit debit from an uncorrected count is exact.
    amount = None
    if transferred != 1 or any(key in balances for _, key in parents):
        first, second = (
            balances[key] if key in balances else Fraction(count[i])
            for i, key in parents
        )
        # The smaller parent can itself be rounded, even into a tie. Carry
        # its exact transfer into the daughter and both parent debits.
        available = first / 2 if left == right else min(first, second)
        # A whole batch can also be the rounded value of an exact tail.
        amount = min(Fraction(max(1.0, transferred)), available)
        if float(amount) != transferred or transferred <= 0:
            raise ValueError(error)
        if amount != float(transferred):
            balances[(-1, next_group)] = amount

    for parent, key in parents:
        old_count = count[parent]
        if amount is None:
            updated_count = old_count - transferred
        else:
            previous = balances.pop(key, None)
            if previous is None:
                previous = Fraction(old_count)
            remaining = previous - amount
            updated_count = float(remaining)
            if remaining != updated_count:
                if updated_count == 0:
                    raise ValueError(error)
                balances[key] = remaining
        # Check each observable debit, including both legs of a self-pair.
        actual = old_count - updated_count
        if (
            actual <= 0
            or abs(actual - transferred)
            > DEBIT_RELATIVE_TOLERANCE * transferred
            or updated_count < 0
        ):
            raise ValueError(error)
        count[parent] = updated_count


def _collide_cohorts_with_delta(
    mass,
    count,
    charge,
    subgroup,
    origin,
    left,
    right,
    transferred,
    size_first,
    *,
    balances=None,
):
    """Replace selected parent measures with a conservative point daughter."""
    with np.errstate(over="raise", invalid="raise"):
        daughter_mass = mass[left] + mass[right]
    daughter_charge = int(charge[left]) + int(charge[right])
    if not np.iinfo(np.int64).min <= daughter_charge <= np.iinfo(np.int64).max:
        raise OverflowError("statistical daughter charge outside int64")
    # Packets also admit unsigned integers. Never wrap a surviving charge.
    if charge.dtype.kind == "u" and int(charge.max()) > np.iinfo(np.int64).max:
        raise OverflowError("statistical cohort charge outside int64")
    next_group = int(subgroup.max()) + 1
    _debit_parents(
        count,
        subgroup,
        origin,
        left,
        right,
        transferred,
        next_group,
        {} if balances is None else balances,
    )
    live = count > 0
    if size_first and np.count_nonzero(live) + 1 > _get_size_first_cohort_limit(
        mass.shape[1] - 1
    ):
        raise OverflowError("statistical size-first cohort workspace exceeded")
    mass = np.vstack((mass[live], daughter_mass))
    count = np.append(count[live], transferred)
    # A daughter can exceed the int32 range of its fitted parents.
    charge = np.concatenate((charge[live], [daughter_charge]), dtype=np.int64)
    subgroup = np.append(subgroup[live], next_group)
    origin = np.append(origin[live], -1)
    return (
        mass,
        count,
        charge,
        subgroup,
        origin,
        live,
        daughter_mass,
        daughter_charge,
    )


def _collide_cohorts(
    mass, count, charge, subgroup, origin, left, right, transferred, size_first
):
    """Replace selected parent measures with a conservative point daughter.

    Args:
        mass: Wet component masses (kg/member).
        count: Physical multiplicity per cohort.
        charge: Elementary charges per member.
        subgroup: Finite-population labels.
        origin: Source shape edge or minus one for an existing daughter.
        left: Index of the first parent.
        right: Index of the second parent (can equal left).
        transferred: Physical count of new daughters.
        size_first: Whether to guard the linear cohort workspace.

    Returns:
        Updated wet masses, counts, charges, subgroup labels and origins in
        stable order, with the new daughter appended after surviving parents.
    """
    return _collide_cohorts_with_delta(
        mass,
        count,
        charge,
        subgroup,
        origin,
        left,
        right,
        transferred,
        size_first,
    )[:5]


@dataclass
class _FullPairProposal:
    """Upper-triangle event table for one fixed physical population."""

    first: np.ndarray
    second: np.ndarray
    amount: np.ndarray
    pair_prefix: np.ndarray

    def select(self, tickets):
        """Select an unordered physical pair by its cumulative event rate.

        Args:
            tickets: A single open-interval uniform pair ticket.

        Returns:
            Both cohort indices and physical daughter multiplicity.
        """
        total = self.pair_prefix[-1]
        threshold = min(tickets[0] * total, np.nextafter(total, 0))
        index = np.searchsorted(self.pair_prefix, threshold, side="right")
        return self.first[index], self.second[index], self.amount[index]


def _build_proposal(
    process,
    state,
    density,
    temperature,
    pressure,
    volume,
    *,
    pair_cache=None,
    algorithm_mode="optimized",
):
    """Choose the exact full table or the Brownian size envelope for a race.

    Args:
        process: Native coagulation process and controls.
        state: Member masses, physical counts, charges and subgroup IDs.
        density: Wet material densities (kg/m³).
        temperature: Box air temperature (K).
        pressure: Box air pressure (Pa).
        volume: Physical box volume (m³).
        pair_cache: Optional incremental pairwise kernel cache for optimized
            full-pair execution.
        algorithm_mode: Implementation mode: ``"optimized"`` or ``"reference"``.

    Returns:
        A fixed-state proposal carrying cumulative rates in inverse seconds.
    """
    if process.statistical_sampler == "size_first":
        from particula.dynamics.coagulation._statistical_size_first import (
            BrownianSizeProposal,
        )

        mass, count, _, subgroup = state
        return BrownianSizeProposal.from_cohorts(
            mass, count, subgroup, density, temperature, pressure, volume
        )
    if pair_cache is not None:
        _, count, _, subgroup = state
        first, second, pair_kernel = _pair_kernel_from_matrix(
            pair_cache.kernel,
            count,
            subgroup,
            process.statistical_max_pair_evaluations,
        )
        first, second, amount, hazard = _get_pair_race_from_kernel(
            first,
            second,
            pair_kernel,
            count,
            volume,
            max_batch_size=process.statistical_max_batch_size,
        )
        return _FullPairProposal(first, second, amount, np.cumsum(hazard))
    first, second, amount, hazard = _get_pair_race(
        process.coagulation_strategy,
        state,
        density,
        temperature,
        pressure,
        volume,
        process.statistical_max_pair_evaluations,
        algorithm_mode=algorithm_mode,
        max_batch_size=process.statistical_max_batch_size,
    )
    return _FullPairProposal(first, second, amount, np.cumsum(hazard))


def _advance_box(  # noqa: C901
    process, layout, index, duration, temperature, pressure
):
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
    algorithm_mode = validate_algorithm_mode(
        getattr(process, "algorithm_mode", "optimized")
    )
    mass, count, charge, subgroup = layout.box_arrays(index)
    origin = np.arange(len(count), dtype=int)
    balances: dict[tuple[int, int], Fraction] = {}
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
    proposals = 0
    proposal = None
    size_first = process.statistical_sampler == "size_first"
    pair_cache = None
    if (
        algorithm_mode == "optimized"
        and not size_first
        and count.sum() > 1
        and len(count) * (len(count) + 1) // 2
        <= process.statistical_max_pair_evaluations
    ):
        components = _pairwise_components(process.coagulation_strategy)
        if components is not None:
            pair_cache = _IncrementalPairCache.create(
                components, mass, charge, density, temperature, pressure
            )
    while elapsed < duration and count.sum() > 1:
        if proposal is None:
            proposal = _build_proposal(
                process,
                (mass, count, charge, subgroup),
                density,
                temperature,
                pressure,
                volume,
                pair_cache=pair_cache,
                algorithm_mode=algorithm_mode,
            )
        if not proposal.pair_prefix.size:
            break
        total = proposal.pair_prefix[-1]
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
        elapsed += wait
        if size_first and proposals >= process.statistical_max_pair_evaluations:
            raise RuntimeError(
                "statistical coagulation proposal budget exhausted"
            )
        proposals += 1
        tickets = [
            get_statistical_ticket(key, counter + offset)
            for offset in range(4 if size_first else 1)
        ]
        counter += len(tickets)
        result = proposal.select(tickets)
        if result is None:
            continue
        left, right, transferred = result
        proposal = None
        if events >= process.statistical_max_events:
            raise RuntimeError("statistical coagulation event budget exhausted")
        (
            mass,
            count,
            charge,
            subgroup,
            origin,
            live,
            daughter_mass,
            daughter_charge,
        ) = _collide_cohorts_with_delta(
            mass,
            count,
            charge,
            subgroup,
            origin,
            left,
            right,
            transferred,
            size_first,
            balances=balances,
        )
        if pair_cache is not None and not pair_cache.update(
            live, daughter_mass, daughter_charge
        ):
            pair_cache = None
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
    from particula.dynamics import BrownianCoagulationStrategy
    from particula.dynamics.coagulation.statistical_kernel import (
        validate_statistical_kernel_strategy,
    )

    validate_aerosol_structure(
        aerosol.particles, aerosol.gas, aerosol.environment
    )
    validate_statistical_kernel_strategy(process.coagulation_strategy)
    if process.statistical_sampler not in ("full_pairs", "size_first"):
        raise ValueError(
            "statistical_sampler must be 'full_pairs' or 'size_first'"
        )
    if (
        process.statistical_sampler == "size_first"
        and type(process.coagulation_strategy)
        is not BrownianCoagulationStrategy
    ):
        raise ValueError(
            "size_first requires the native Brownian coagulation strategy"
        )
    if (
        process.statistical_sampler == "size_first"
        and process.coagulation_strategy.mobility_diameter is not None
    ):
        raise ValueError("mobility_diameter requires full_pairs sampling")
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


def _get_size_first_cohort_limit(dry_species):
    """Bound refinement by linear scratch storage before creating new flanks.

    Args:
        dry_species: Number of dry material columns per cohort.

    Returns:
        Cohort limit based on a 256 MiB per-box allowance for geometry and
        transient arrays (12 wet component vectors and 32 scalars per cohort).
    """
    return (256 * 1024**2) // (8 * (12 * (dry_species + 1) + 32))


@unqualified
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
            max_cohorts=(
                _get_size_first_cohort_limit(aerosol.particles.n_species)
                if process.statistical_sampler == "size_first"
                else None
            ),
        )
        _bind_cycle_clocks(aerosol, layout, "coagulation")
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


@unqualified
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
        if process.statistical_sampler == "size_first":
            from particula.dynamics.coagulation._statistical_size_first import (
                get_brownian_size_number_rate,
            )

            rates[index] = get_brownian_size_number_rate(
                layout.box_arrays(index),
                density,
                aerosol.environment.temperature[index],
                aerosol.environment.pressure[index],
                volume,
                process.statistical_max_pair_evaluations,
            )
            continue
        state = layout.box_arrays(index)
        first, second, kernel = _get_full_pair_kernel(
            process.coagulation_strategy,
            state,
            density,
            aerosol.environment.temperature[index],
            aerosol.environment.pressure[index],
            process.statistical_max_pair_evaluations,
            algorithm_mode=validate_algorithm_mode(
                getattr(process, "algorithm_mode", "optimized")
            ),
        )
        if not first.size:
            continue
        # Number-density loss depends directly on concentrations, even when
        # the total event rate for a very large parcel exceeds float64.
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            concentration = state[1] / volume
            rates[index] = -np.sum(
                _get_weighted_rates(
                    kernel, concentration[first], concentration[second]
                )
            )
    return rates
