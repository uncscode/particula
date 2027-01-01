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
from particula.particles.statistical_exchange import (
    _get_rebuilt_origins,
    _stored_trace_sums,
)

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


def _loss_trace_shifts(weights, edge_rows, group, mass, count):
    """Preserve combined trace mass (kg) for each row and material."""
    shift = np.frexp(weights)[1] - 1
    # A large row weight can erase a material even when all counts fit.
    # Inspect traces only on shared rows, leaving ordinary scales intact.
    shared = (np.bincount(edge_rows) > 1) & (weights >= 1)
    if not np.any(shared):
        return shift
    with np.errstate(under="ignore"):
        stored_mass = mass * count[:, :, None]
    trace = (
        shared[edge_rows, None, None]
        & (mass > 0)
        & (stored_mass < np.finfo(float).tiny)
    )
    if not np.any(trace):
        return shift
    # Keep nonzero contributions to an already normal material inventory.
    # A vanished contribution still needs checking, even beside a bulk one.
    normal = np.zeros((len(weights), mass.shape[2]), dtype=bool)
    np.logical_or.at(
        normal, edge_rows, (stored_mass >= np.finfo(float).tiny).any(axis=1)
    )
    edge, end, species = np.nonzero(
        trace & (~normal[edge_rows, None, :] | (stored_mass == 0))
    )
    if not edge.size:
        return shift
    rows = edge_rows[edge]
    members = count[edge, end] * weights[rows]
    amounts = mass[edge, end, species]
    _, first, index = np.unique(
        rows * mass.shape[2] + species, return_index=True, return_inverse=True
    )
    # Separate endpoint products can round to zero even when their sum
    # survives. Round the exact sum once, then check packet reduction order.
    totals = [Fraction() for _ in first]
    for key, n, m in zip(index, members, amounts, strict=True):
        totals[key] += Fraction(n) * Fraction(m)
    target = np.asarray(totals, dtype=float)
    material_rows = rows[first]
    with np.errstate(under="ignore"):
        # Keep a working scale. Otherwise try physical units, then up to
        # one full significand of shifts to recover a combined trace.
        for _ in range(np.finfo(float).nmant + 3):
            stored = np.ldexp(members, -shift[rows]) * amounts
            sums = _stored_trace_sums(stored, index, edge, group)
            lost = np.ldexp(sums, shift[material_rows]) != target
            if not np.any(lost):
                return shift
            retry = material_rows[lost]
            shift[retry] = np.minimum(0, shift[retry] - 1)
    raise ValueError("unrepresentable statistical survivor inventory")


def _get_loss_packet(weights, at_risk, row, group, mass, count, **metadata):
    """Fit the dry diameter moment without losing a trace endpoint or mass.

    Rows switched to physical units can overflow the intermediate sum of
    dry mass times diameter, even when both mass and mean diameter fit.
    Adjust only affected weights in place. Prefer physical units, lowering
    the scale for trace material or raising it for an overflowing moment.
    """
    from particula.particles._statistical.condensation_shape import (
        _get_shape_packet,
    )

    def build(stored):
        return _get_shape_packet(
            row=row, group=group, mass=mass, count=stored, **metadata
        )

    edge_rows = row[group]
    shift = _loss_trace_shifts(weights, edge_rows, group, mass, count)
    affected = np.ldexp(1.0, shift) != weights
    if not np.any(at_risk) and not np.any(affected):
        return build(count)
    # Put affected rows in physical units for the moment search. Unchanged
    # rows keep their original counts and weight bit for bit.
    if np.any(affected):
        changed = affected[edge_rows]
        count[changed] *= weights[edge_rows[changed], None]
        weights[affected] = 1.0
    shift[~affected] = 0
    affected[edge_rows[at_risk]] = True
    # A trial can overflow the intermediate moment. Inspect its target
    # before publishing or validating the packet with the final weight.
    with np.errstate(over="ignore", invalid="ignore"):
        stored_counts = np.ldexp(count, -shift[edge_rows, None])
        if not np.isfinite(stored_counts).all():
            raise ValueError("unrepresentable statistical survivor count")
        packet = build(stored_counts)
    failed = ~np.isfinite(packet["target"])
    if not np.any(failed):
        weights[:] = np.ldexp(weights, shift)
        return packet

    # The count floor is a power of two. Subtract exponents instead of
    # dividing by the floor, which can overflow for ordinary large counts.
    upper = shift.copy()
    upper[affected & (shift == 0)] = np.finfo(float).maxexp - 1
    edge, end = np.nonzero(count)
    limit = np.frexp(count[edge, end])[1] - np.frexp(MIN_POSITIVE_COUNT)[1]
    np.minimum.at(upper, edge_rows[edge], limit)
    lower = shift.copy()
    # For a fixed profile, doubling the weight halves the stored moment.
    # Bisect each row independently over at most 1024 possible exponents.
    while True:
        overflow = np.zeros(len(weights), dtype=bool)
        overflow[row[failed]] = True
        if np.any(overflow & (shift == upper)):
            raise ValueError("unrepresentable statistical survivor moment")
        lower[overflow] = shift[overflow] + 1
        upper[~overflow] = shift[~overflow]
        if np.array_equal(lower, shift):
            break
        shift = (lower + upper) // 2
        with np.errstate(over="ignore", invalid="ignore"):
            packet = build(np.ldexp(count, -shift[edge_rows, None]))
        failed = ~np.isfinite(packet["target"])

    # Even the smallest weight that fits the moment can round a trace
    # species or water contribution when stored per unit of weight.
    changed = shift[edge_rows] > 0
    with np.errstate(under="ignore"):
        physical = mass[changed] * count[changed, :, None]
        stored = mass[changed] * packet["node_count"][changed, :, None]
        recovered = np.ldexp(stored, shift[edge_rows[changed], None, None])
    if not np.array_equal(physical, recovered):
        raise ValueError("unrepresentable statistical survivor inventory")
    weights[:] = np.ldexp(weights, shift)
    return packet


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
    restored.clock += elapsed
    if not np.isfinite(restored.clock) or (
        elapsed and restored.clock == initial.clock
    ):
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
    return restored


def _step(process, aerosol, dilution, duration):
    """Stage the entire physical particle and gas update before publication."""
    particles = aerosol.particles
    layout = get_loss_layout(particles)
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
        wet_loss = removed @ mass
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
