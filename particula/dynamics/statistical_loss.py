"""Expected or physical-member survival on statistical mass-flank cohorts."""

from copy import deepcopy
from fractions import Fraction
from numbers import Integral

import numpy as np

from particula import _cpu_batch
from particula.aerosol_validation import validate_aerosol_structure
from particula.dynamics.coagulation.statistical_coagulation import (
    StatisticalCoagulationLayout,
    get_statistical_ticket,
)
from particula.dynamics.dilution import DilutionStrategy
from particula.dynamics.wall_loss.wall_loss_strategies import WallLossStrategy
from particula.particles._statistical.packet_ops import MIN_POSITIVE_COUNT
from particula.particles.statistical_exchange import _get_rebuilt_origins
from particula.runnable import _bind_cycle_clocks, _clock_interval

MAX_BINOMIAL_GAPS = 65536


def _attenuate(amount, depth):
    """Evaluate exponential survival when its unscaled factor underflows."""
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        return np.where(
            depth > 700,
            np.exp(np.log(amount) - depth),
            amount * np.exp(-depth),
        )


def validate_survival(mode):
    """Return the configured statistical member-survival law."""
    if mode not in ("expected", "binomial"):
        raise ValueError("statistical_survival must be expected or binomial")
    return mode


def validate_process(process):
    """Validate loss physics and return the dilution rate if present."""
    validate_survival(process.statistical_survival)
    if hasattr(process, "dilution_strategy"):
        strategy = process.dilution_strategy
        if type(strategy) is not DilutionStrategy:
            raise NotImplementedError(
                "statistical dilution requires DilutionStrategy"
            )
        if not np.isfinite(strategy.coefficient) or strategy.coefficient < 0:
            raise ValueError(
                "dilution coefficient must be finite and nonnegative"
            )
        return float(strategy.coefficient)
    strategy = process.wall_loss_strategy
    if (
        not isinstance(strategy, WallLossStrategy)
        or strategy.distribution_type != "particle_resolved"
    ):
        raise ValueError(
            "statistical walls require a particle_resolved wall-loss strategy"
        )
    strategy._validate_configuration()
    return None


def get_loss_layout(particles):
    """Bind one physical wet member at the integral mean of every live flank."""
    return StatisticalCoagulationLayout.from_particles(
        particles, max_cohorts=np.iinfo(np.int32).max, max_ranks=None
    )


def get_stream_keys(particles, stream_keys=None):
    """Bind the stable uint64 RNG key of each parcel."""
    if stream_keys is None:
        stream_keys = [
            np.random.SeedSequence(
                (int(box.rng[0]), box_id, 0x1055)
            ).generate_state(1, dtype=np.uint64)[0]
            for box, box_id in zip(
                particles.boxes, particles.box_ids, strict=True
            )
        ]
    if (
        len(stream_keys) != particles.n_boxes
        or len(set(stream_keys)) != particles.n_boxes
        or any(
            not isinstance(key, Integral)
            or isinstance(key, bool)
            or not 0 <= int(key) < 2**64
            for key in stream_keys
        )
    ):
        raise ValueError(
            "statistical loss needs distinct uint64 stream keys per box"
        )
    return np.asarray(stream_keys, dtype=np.uint64)


def empty_sink(boxes, species, gases):
    """Allocate per-box loss inventories in native SI and charge units."""
    return dict(
        number=np.zeros(boxes),
        dry_species_mass=np.zeros((boxes, species)),
        water_mass=np.zeros(boxes),
        charge=np.zeros(boxes),
        gas_mass=np.zeros((boxes, gases)),
    )


def _coefficients(
    process, dilution, mass, charge, density, temperature, pressure
):
    """Return loss coefficients (s⁻¹) from the native wet-size/charge law."""
    if dilution is not None or not len(mass):
        return np.full(len(mass), 0.0 if dilution is None else dilution)
    volume = (mass / density).sum(axis=-1)
    radius = np.cbrt(volume * (3 / (4 * np.pi)))
    effective = mass.sum(axis=-1) / volume
    strategy = process.wall_loss_strategy
    if hasattr(strategy, "compute_coefficient_from_arrays"):
        # The native image-charge helper evaluates a dense pair matrix to
        # obtain its diagonal. Limit peak memory while preserving that law.
        chunk = 256
        result = np.concatenate(
            [
                strategy.compute_coefficient_from_arrays(
                    radius[start : start + chunk],
                    effective[start : start + chunk],
                    charge[start : start + chunk],
                    temperature,
                    pressure,
                )
                for start in range(0, len(mass), chunk)
            ]
        )
    else:
        result = strategy.loss_coefficient_for_particles(
            radius, effective, temperature, pressure
        )
    result = np.asarray(result, dtype=float)
    if (
        result.shape != (len(mass),)
        or not np.isfinite(result).all()
        or np.any(result < 0)
    ):
        raise ValueError(
            "wall-loss coefficient must be finite nonnegative cohort data"
        )
    return result


def _binomial_survivors(count, depth, key, cursor):
    """Sample integral physical members, skipping gaps between rare outcomes.

    Args:
        count: Integral physical number, exactly representable in fp64.
        depth: Integrated loss coefficient (dimensionless, nonnegative).
        key: Box-local SplitMix64 key.
        cursor: First unused counter in the reserved range.

    Returns:
        Surviving member count and next unused counter. All deterministic
        limiting cases leave the counter untouched.
    """
    if count > 2**53 or count != np.floor(count):
        raise ValueError(
            "binomial survival requires integral cohort counts up to 2**53"
        )
    population = int(count)
    if not population or not depth:
        return count, cursor
    survival = np.exp(-depth)
    if survival == 0:
        return 0.0, cursor
    if cursor + population >= 2**64:
        raise OverflowError("statistical loss RNG counter exhausted")
    rare_losses = depth <= np.log(2.0)
    denominator = depth if rare_losses else -np.log1p(-survival)
    probability = -np.expm1(-depth) if rare_losses else survival
    if population * probability > MAX_BINOMIAL_GAPS:
        raise ValueError("binomial survival exceeds the rare-event work limit")
    remaining = population
    rare = 0
    while remaining:
        deviate = -np.log(get_statistical_ticket(key, cursor + rare))
        if deviate >= remaining * denominator:
            break
        gap = deviate / denominator
        if gap >= remaining:
            break
        remaining -= 1 + int(gap)
        rare += 1
        if rare > MAX_BINOMIAL_GAPS * 2:
            raise ValueError(
                "binomial survival exceeds the rare-event work limit"
            )
    return float(
        population - rare if rare_losses else rare
    ), cursor + population


def _validate_aerosol(aerosol, writes_gas):
    """Preflight all boxes, gas units, forcing and mutable gas ownership."""
    validate_aerosol_structure(
        aerosol.particles, aerosol.gas, aerosol.environment
    )
    if aerosol.fields.specs:
        raise NotImplementedError(
            "statistical loss has no extension-field projection"
        )
    for value in (
        aerosol.environment.temperature,
        aerosol.environment.pressure,
    ):
        if not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError(
                "loss needs finite positive temperature and pressure"
            )
    gas = aerosol.gas.concentration
    if gas.dtype != np.float64 or not np.isfinite(gas).all() or np.any(gas < 0):
        raise ValueError(
            "statistical loss needs finite nonnegative fp64 gas concentrations"
        )
    if writes_gas:
        if not gas.flags.writeable:
            raise ValueError("gas concentration must be writable for dilution")
        protected = [
            aerosol.environment.temperature,
            aerosol.environment.pressure,
            aerosol.environment.saturation_ratio,
            aerosol.gas.molar_mass,
            aerosol.gas.partitioning,
            aerosol.particles.volume,
        ]
        for box in aerosol.particles.boxes:
            protected.extend(box.packet.values())
            protected.extend(
                (box.weight, box.row_ids, box.role, box.rng, box.allocation)
            )
        if any(np.shares_memory(gas, value) for value in protected):
            raise ValueError(
                "gas dilution destination aliases protected storage"
            )


def _rounded_material_sum(terms):
    """Round nonnegative kg contributions without a growing denominator."""
    # The smallest float64 is 2**-1074. Keep another significand of
    # precision below it, plus enough bits for every discarded remainder.
    # Each term then contributes at most one unit of uncertainty.
    scale = 1 << (1074 + 53 + len(terms).bit_length())
    lower = uncertainty = 0
    for term in terms:
        units, remainder = divmod(term.numerator * scale, term.denominator)
        lower += units
        uncertainty += bool(remainder)
    rounded = lower / scale
    try:
        upper = (lower + uncertainty) / scale
    except OverflowError:
        # Only the upper bound crossed the overflow midpoint. The exact
        # sum may still round to the largest finite float.
        upper = np.inf
    if rounded == upper:
        return rounded
    # The interval straddles a rounding midpoint. Combine exact terms in
    # pairs so a long partial sum is never updated one flank at a time.
    while len(terms) > 1:
        if len(terms) % 2:
            terms = [*terms, Fraction()]
        terms = [a + b for a, b in zip(terms[::2], terms[1::2], strict=True)]
    return float(terms[0])


def _endpoint_totals(mass, counts, *, scales=None):
    """Round the summed physical endpoint products once per material."""
    totals = np.zeros(mass.shape[2])
    try:
        for material in range(mass.shape[2]):
            terms = []
            for edge, end in zip(
                *np.nonzero(mass[:, :, material]), strict=True
            ):
                product = Fraction(mass[edge, end, material]) * Fraction(
                    counts[edge, end]
                )
                terms.append(
                    product if scales is None else product * scales[edge]
                )
            totals[material] = _rounded_material_sum(terms)
        return totals
    except OverflowError as error:
        raise ValueError(
            "statistical material inventory exceeds fp64 range"
        ) from error


def _trace_sink_materials(packet):
    """Identify kg/member values that can underflow in a flank average."""
    mass = packet["node_mass"]
    # A non-point flank has endpoint shares between one and two thirds.
    return np.flatnonzero(
        ((mass > 0) & (mass < 3 * MIN_POSITIVE_COUNT)).any((0, 1))
    )


def _restore_trace_sink(layout, box, initial, removed, materials, sink):
    """Apply each step's removed fraction to the bound endpoint inventory."""
    packet = layout.packets[box]
    rows = packet["row"][packet["edge_group"]]
    weights = layout.template.boxes[box].weight[rows]
    # The physical flank total has already rounded. Dividing it by its
    # stored total can miss the original weight even at full retirement.
    # A prepared step may remove only the remainder of the bound count.
    scales = [
        Fraction(weight) * Fraction(amount) / Fraction(total)
        for weight, amount, total in zip(weights, removed, initial, strict=True)
    ]
    sink[materials] = _endpoint_totals(
        packet["node_mass"][:, :, materials],
        packet["node_count"],
        scales=scales,
    )


def _inventory_tolerance(expected, endpoints):
    """Bound physical kg roundoff for a normal stored material sum."""
    tolerance = endpoints * np.finfo(float).eps * expected
    # Conversion to subnormal kg can round the sum a second time. Allow
    # one unit only within the relative loss budget. Multiplying a tiny
    # amount by that budget would itself round to zero or one unit.
    unit = np.finfo(float).smallest_subnormal
    small = expected < MIN_POSITIVE_COUNT
    tolerance[small] = unit * (
        unit / np.maximum(expected[small], unit) <= 2e-13
    )
    return tolerance


def _fit_loss_row(packet, edges, groups, weight, previous, prior_target):
    """Fit one exceptional row to the count, material and diameter bounds.

    Only the row weight changes. Evaluate the same packet reduction used by
    the inventory readers, including all contributors to each dry species
    and water. Individual endpoint products may round in opposite directions.
    """
    from particula.particles._statistical.condensation_shape import (
        _get_node_inventory,
        _get_shape_packet,
        _sum_by_group,
    )

    mass = packet["node_mass"][edges]
    physical = packet["node_count"][edges] * weight
    group = np.searchsorted(groups, packet["edge_group"][edges])
    row = np.zeros_like(groups)
    # Round the exact physical sum once, independent of the storage scale.
    expected = _endpoint_totals(mass, physical)
    tolerance = _inventory_tolerance(expected, physical.size)
    dry = np.bincount(group, weights=mass[:, :, :-1].any((1, 2))) > 0
    keep_diameter = dry & (prior_target[groups] > 0)

    def evaluate(exponent, *, resolve_moment=False):
        """Check the actual reduced totals and diameter at one binary scale."""
        stored = np.ldexp(physical, -exponent)
        if not np.isfinite(stored).all():
            return "moment"
        candidate = _get_shape_packet(
            packet["registry"],
            packet["rho"],
            row,
            packet["charge"][groups],
            group,
            mass,
            stored,
            packet["draws"][edges],
        )
        if any(
            not np.isfinite(candidate[key]).all()
            for key in ("count", "total", "water", "target")
        ):
            return "moment"
        inventory = _get_node_inventory(candidate)
        target = candidate["target"]
        unresolved = (
            target * inventory[:, :-1].sum(1) < MIN_POSITIVE_COUNT
            if resolve_moment
            else target == 0
        )
        if np.any(keep_diameter & unresolved):
            return "diameter"
        amounts = _sum_by_group(row, inventory, 1)[0]
        # A subnormal stored sum must still recover the exact physical kg.
        allowed = np.where(amounts >= MIN_POSITIVE_COUNT, tolerance, 0.0)
        recovered = np.ldexp(amounts, exponent)
        if np.any(np.abs(recovered - expected) > allowed):
            return "inventory"
        return None

    # No larger binary scale can keep the smallest stored endpoint normal.
    upper = min(
        np.finfo(float).maxexp - 1,
        int(np.frexp(physical[physical > 0].min())[1])
        - int(np.frexp(MIN_POSITIVE_COUNT)[1]),
    )
    preferred = int(np.frexp(weight)[1]) - 1
    # The inventory search starts at unit weight. If this is coarser
    # than the preferred scale, it can round a previously normal moment
    # into the subnormal range. Check both starting points before accepting
    # that loss of precision. The physical endpoint floor admits weight one.
    for start in (preferred, 0) if preferred < 0 else (preferred,):
        failure = evaluate(start, resolve_moment=True)
        if failure is None:
            return np.ldexp(1.0, start)
        if failure == "diameter":
            resolved = _diameter_scale(evaluate, start, previous, physical)
            if resolved is not None:
                return resolved
            break

    return _search_loss_scale(evaluate, expected, upper)


def _diameter_scale(evaluate, preferred, previous, physical):
    """Prefer a normal moment while keeping every companion flank finite."""
    # Keep the original weight when it still resolves the moment.
    source = int(np.frexp(max(previous, MIN_POSITIVE_COUNT))[1]) - 1
    if source < preferred and evaluate(source, resolve_moment=True) is None:
        return np.ldexp(1.0, source)

    # Even the source moment can be subnormal. Find the largest weight
    # that resolves every moment. Smaller weights increase stored moments
    # until a count or moment overflows.
    minimum = max(
        np.finfo(float).minexp,
        int(np.frexp(physical.max())[1]) - np.finfo(float).maxexp,
    )
    lower = minimum
    upper = preferred - 1
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if evaluate(middle, resolve_moment=True) == "diameter":
            upper = middle - 1
        else:
            lower = middle
    # Material rounding need not be monotone. Check finer scales only
    # if the coarsest resolved moment misses the inventory.
    for shift in range(upper, minimum - 1, -1):
        failure = evaluate(shift, resolve_moment=True)
        if failure is None:
            return np.ldexp(1.0, shift)
        if failure != "inventory":
            break
    if evaluate(preferred) is None:
        return np.ldexp(1.0, preferred)
    return None


def _first_finite_shift(evaluate, lower, upper):
    """Bisect the overflow boundary independently of material rounding."""
    while lower < upper:
        middle = (lower + upper) // 2
        if evaluate(middle) == "moment":
            lower = middle + 1
        else:
            upper = middle
    return lower


def _search_loss_scale(evaluate, expected, upper):
    """Search binary weights within the normal count and moment bounds."""
    # In physical units the trace has the full float64 exponent range.
    # Try smaller weights for rounded traces, until a stored sum overflows.
    for exponent in range(0, np.finfo(float).minexp - 1, -1):
        failure = evaluate(exponent)
        if failure is None:
            return np.ldexp(1.0, exponent)
        if failure == "moment":
            break

    # A larger weight can keep a large moment finite. Bisect the overflow
    # boundary, then check combined inventories, which need not be monotone.
    lower = _first_finite_shift(evaluate, 1, upper)
    for exponent in range(lower, upper + 1):
        failure = evaluate(exponent)
        if failure is None:
            return np.ldexp(1.0, exponent)
        # Coarser binary units cannot recover a missing low mass bit.
        if np.any(
            np.ldexp(np.ldexp(expected, -exponent), exponent) != expected
        ):
            break
    raise ValueError(f"unrepresentable statistical survivor {failure}")


def _get_loss_packet(
    weights,
    at_risk,
    previous,
    prior_target,
    row,
    group,
    mass,
    count,
    **metadata,
):
    """Keep the ordinary binary weights and refit only extreme rows."""
    from particula.particles._statistical.condensation_shape import (
        _get_shape_packet,
    )

    def build():
        return _get_shape_packet(
            row=row, group=group, mass=mass, count=count, **metadata
        )

    edge_rows = row[group]
    # A physical or stored trace can underflow even on a single flank.
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        packet = build()
        products = mass * count[:, :, None]
        floor = MIN_POSITIVE_COUNT / np.minimum(weights[edge_rows], 1.0)
        trace = ((mass > 0) & (products < floor[:, None, None])).any((1, 2))
        # A finite stored inventory can overflow in physical kilograms.
        affected = ~np.isfinite(packet["total"] * weights) | ~np.isfinite(
            packet["water"] * weights
        )
        affected[edge_rows[trace | at_risk]] = True
        failed = ~np.isfinite(packet["target"]) | ~np.isfinite(packet["count"])
        # The dry mass can be normal while its diameter moment underflows.
        dry = np.bincount(group, weights=products[:, :, :-1].sum((1, 2)))
        failed |= (prior_target > 0) & (
            packet["target"] * dry < MIN_POSITIVE_COUNT
        )
        affected[row[failed]] = True
        changed = False
        for index in np.flatnonzero(affected):
            edges = np.flatnonzero(edge_rows == index)
            groups = np.flatnonzero(row == index)
            scale = _fit_loss_row(
                packet,
                edges,
                groups,
                weights[index],
                previous[index],
                prior_target,
            )
            if scale != weights[index]:
                count[edges] = count[edges] * weights[index] / scale
                weights[index] = scale
                changed = True
        return build() if changed else packet


def _check_loss_inventory(box):
    """Require finite represented kilograms across all survivor rows."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        water = box.weight @ box.packet["water"]
        # Total dry mass bounds each species. Only reconstruct the species
        # columns near overflow, where the sum across species may itself
        # overflow even though every individual column fits.
        dry = box.weight @ box.packet["total"]
        if dry >= np.finfo(float).max / 2:
            dry = box.get_row_inventory().sum(0)
    if not np.isfinite(water) or not np.isfinite(dry).all():
        raise ValueError(
            "statistical survivor box inventory exceeds fp64 range"
        )


def _restore_loss_box(layout, box_index, mass, count, charge, elapsed):
    """Restore surviving affine geometry with well-conditioned row scales.

    Args:
        layout: Bound physical flanks and original row metadata.
        box_index: Parcel index in the bound population.
        mass: Integral mean wet material masses (kg/member) on each flank.
        count: Physical survivor multiplicity per flank.
        charge: Signed elementary charge per member on each flank.
        elapsed: Simulated seconds since binding.

    Returns:
        An owned, validated box with active rows, stable IDs and surviving
        dry-mass and composition profiles. Retired flanks contribute no mass.
    """
    from particula.particles._statistical.condensation_shape import (
        _get_initial_cloud_allocation,
    )

    template = layout.template
    initial = template.boxes[box_index]
    original = layout.box_arrays(box_index)[1]
    if np.array_equal(original, count) or not np.any(count):
        return layout.restore_box(
            box_index,
            mass,
            count,
            charge,
            np.arange(len(count)),
            elapsed=elapsed,
        )
    packet = layout.packets[box_index]
    restored = deepcopy(initial)
    start, endpoint = _clock_interval(layout, box_index, initial.clock)
    # Only the first leaf advances the clock in place. Growth may have
    # already replaced an integer array with a fractional scalar endpoint.
    if endpoint is None:
        restored.clock += elapsed
        endpoint = restored.clock
    if not np.isfinite(restored.clock) or (elapsed and endpoint == start):
        raise ValueError("statistical loss clock cannot advance")
    if not packet["controller"]:
        restored.allocation[0] = _get_initial_cloud_allocation(
            packet, initial.weight
        )
    live = count > 0
    if np.any(count[live] < MIN_POSITIVE_COUNT):
        raise ValueError("statistical survivor count below MIN_POSITIVE_COUNT")
    groups, edges = np.unique(packet["edge_group"][live], return_inverse=True)
    rows, group_rows = np.unique(packet["row"][groups], return_inverse=True)
    edge_rows = group_rows[edges]
    largest = np.zeros(len(rows))
    np.maximum.at(largest, edge_rows, count[live])
    # A binary row scale preserves integral counts on successive draws.
    weights = np.ldexp(np.ones_like(largest), np.frexp(largest)[1] - 1)
    fraction = packet["node_count"][live]
    # Compute the smaller endpoint directly to preserve an asymmetric flank.
    smaller = fraction.argmin(axis=1)
    flank = np.arange(len(fraction))
    share = fraction[flank, smaller] / fraction.sum(1)
    # Check the smallest occupied endpoint before division can erase it.
    # A point flank has one occupied endpoint carrying the whole count.
    # Start in physical units on affected rows. Packet construction also
    # checks trace inventories and the dry diameter moment at that scale.
    with np.errstate(under="ignore"):
        smallest = count[live] * np.where(share > 0, share, 1.0)
        at_risk = smallest < MIN_POSITIVE_COUNT * weights[edge_rows]
    weights[edge_rows[at_risk]] = 1.0
    relative = count[live] / weights[edge_rows]
    endpoints = np.empty_like(fraction)
    endpoints[flank, smaller] = relative * share
    endpoints[flank, 1 - smaller] = relative - endpoints[flank, smaller]
    active = fraction > 0
    if np.any(endpoints[active] < MIN_POSITIVE_COUNT) or np.any(
        (endpoints * weights[edge_rows, None])[active] < MIN_POSITIVE_COUNT
    ):
        raise ValueError(
            "statistical survivor endpoint below MIN_POSITIVE_COUNT"
        )
    restored.packet = _get_loss_packet(
        weights,
        at_risk,
        initial.weight[rows],
        packet["target"][groups],
        row=group_rows,
        group=edges,
        mass=packet["node_mass"][live],
        count=endpoints,
        registry=packet["registry"],
        density=packet["rho"],
        charge=packet["charge"][groups],
        draws=packet["draws"][live],
        resolution=packet["resolution"][live],
        controller=True,
        exchange_origin=_get_rebuilt_origins(template, box_index, groups),
    )
    restored.weight = weights
    restored.role = restored.role[rows]
    restored.row_ids = restored.row_ids[rows]
    restored.validate(
        template.n_species, template.capacity, template.buffer_capacity
    )
    _check_loss_inventory(restored)
    return restored


def _step(process, aerosol, dilution, duration):
    """Stage the entire physical particle and gas update before publication."""
    particles = aerosol.particles
    layout = get_loss_layout(particles)
    _bind_cycle_clocks(aerosol, layout)
    gas = aerosol.gas.concentration
    sink = empty_sink(particles.n_boxes, particles.n_species, gas.shape[1])
    keys = get_stream_keys(particles)
    boxes = []
    for index, box in enumerate(particles.boxes):
        mass, count, charge, _ = layout.box_arrays(index)
        coefficient = _coefficients(
            process,
            dilution,
            mass,
            charge,
            np.r_[particles.density, 1000.0],
            aerosol.environment.temperature[index],
            aerosol.environment.pressure[index],
        )
        with np.errstate(over="ignore", under="ignore"):
            depth = coefficient * duration
            survivors = _attenuate(count, depth)
        cursor = int(box.rng[1])
        if process.statistical_survival == "binomial":
            for slot, amount in enumerate(count):
                survivors[slot], cursor = _binomial_survivors(
                    amount, depth[slot], int(keys[index]), cursor
                )
        removed = count - survivors
        sink["number"][index] = removed.sum()
        packet = layout.packets[index]
        materials = _trace_sink_materials(packet)
        # Separately rounded flank products can overflow before the
        # once-rounded endpoint sum replaces these columns.
        sink_mass = mass
        if materials.size:
            sink_mass = mass.copy()
            sink_mass[:, materials] = 0.0
        wet_loss = removed @ sink_mass
        if materials.size:
            _restore_trace_sink(
                layout, index, count, removed, materials, wet_loss
            )
        sink["dry_species_mass"][index] = wet_loss[:-1]
        sink["water_mass"][index] = wet_loss[-1]
        sink["charge"][index] = removed @ charge.astype(float)
        updated = _restore_loss_box(
            layout, index, mass, survivors, charge, duration
        )
        updated.rng[1] = cursor
        boxes.append(updated)
    if dilution is not None:
        with np.errstate(over="ignore", under="ignore"):
            remaining_gas = _attenuate(gas, dilution * duration)
            sink["gas_mass"] = (gas - remaining_gas) * particles.volume[:, None]
    if not all(np.isfinite(values).all() for values in sink.values()):
        raise ValueError("statistical sink inventory exceeds fp64 range")
    if dilution is not None:
        np.copyto(gas, remaining_gas)
    particles.boxes = tuple(boxes)
    return sink


def execute_statistical_loss(process, aerosol, time_step, sub_steps, context):
    """Advance equal loss intervals and report cumulative sinks for this call.

    A completed substep publishes all physical boxes together. Species and
    water sinks are in kg, number is physical multiplicity, charge is signed
    elementary charge and the gas sink is in kg. Only dilution removes gas.
    """
    duration = _cpu_batch.duration(time_step, sub_steps)
    dilution = validate_process(process)
    _validate_aerosol(aerosol, dilution is not None)
    if context is not None:
        from particula.execution import CPUExecutionContext

        if not isinstance(context, CPUExecutionContext):
            raise TypeError("context must be CPUExecutionContext")
        context._begin(aerosol.particles.n_boxes)
    sink = empty_sink(
        aerosol.particles.n_boxes,
        aerosol.particles.n_species,
        aerosol.gas.concentration.shape[1],
    )
    if duration:
        for _ in range(sub_steps):
            delta = _step(process, aerosol, dilution, duration)
            for field in sink:
                sink[field] += delta[field]
            process.last_statistical_sink = sink
    process.last_statistical_sink = sink
    return aerosol


def get_statistical_loss_rate(process, aerosol):
    """Return the expected signed physical number loss (m⁻³ s⁻¹) per box."""
    dilution = validate_process(process)
    _validate_aerosol(aerosol, False)
    layout = get_loss_layout(aerosol.particles)
    particles = aerosol.particles
    result = np.zeros(particles.n_boxes)
    for index, volume in enumerate(particles.volume):
        mass, count, charge, _ = layout.box_arrays(index)
        coefficients = _coefficients(
            process,
            dilution,
            mass,
            charge,
            np.r_[particles.density, 1000.0],
            aerosol.environment.temperature[index],
            aerosol.environment.pressure[index],
        )
        result[index] = -np.sum(coefficients * (count / volume))
    if not np.isfinite(result).all():
        raise ValueError("statistical loss number rate exceeds fp64 range")
    return result
