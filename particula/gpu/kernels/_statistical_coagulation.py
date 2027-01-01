"""Exact weighted event races on resident statistical collision cohorts."""

# mypy: disable-error-code="valid-type"

from typing import no_type_check

import warp as wp

from particula.dynamics.coagulation.statistical_coagulation import (
    DEBIT_RELATIVE_TOLERANCE,
)
from particula.gpu.dynamics.van_der_waals import CaptureData
from particula.gpu.kernels._statistical_coagulation_rate import (
    pair_statistical_rate_for_mode,
)

_DEBIT_TOLERANCE = wp.constant(wp.float64(DEBIT_RELATIVE_TOLERANCE))
_GOLDEN = wp.constant(wp.uint64(0x9E3779B97F4A7C15))
_MIX_FIRST = wp.constant(wp.uint64(0xBF58476D1CE4E5B9))
_MIX_SECOND = wp.constant(wp.uint64(0x94D049BB133111EB))
_COUNTER_LIMIT = wp.constant(wp.uint64(0xFFFFFFFFFFFFFFFF))
_MAX_CHARGE = wp.constant(wp.int64(2**63 - 1))
_MIN_CHARGE = wp.constant(wp.int64(-(2**63)))
_SPHERE = wp.constant(wp.float64(4.1887902047863905))


@wp.struct
class Cohorts:
    """Per-box member kg, physical multiplicity and signed elementary charge."""

    mass: wp.array3d(dtype=wp.float64)
    count: wp.array2d(dtype=wp.float64)
    charge: wp.array2d(dtype=wp.int64)
    origin: wp.array2d(dtype=wp.int32)
    subgroup: wp.array2d(dtype=wp.int32)


@wp.struct
class Race:
    """Per-box status, accepted events, elapsed seconds and row hazard sums."""

    status: wp.array(dtype=wp.int32)
    events: wp.array(dtype=wp.int32)
    extent: wp.array(dtype=wp.int32)
    elapsed: wp.array(dtype=wp.float64)
    radius: wp.array2d(dtype=wp.float64)
    wet_mass: wp.array2d(dtype=wp.float64)
    row_rate: wp.array2d(dtype=wp.float64)
    rate: wp.array(dtype=wp.float64)
    settling_density: wp.array(dtype=wp.float64)
    subgroup_count: wp.array2d(dtype=wp.float64)


@wp.struct
class Forcing:
    """Per-box temperature, pressure, dissipation, fluid density and m³."""

    temperature: wp.array(dtype=wp.float64)
    pressure: wp.array(dtype=wp.float64)
    dissipation: wp.array(dtype=wp.float64)
    fluid_density: wp.array(dtype=wp.float64)
    volume: wp.array(dtype=wp.float64)
    max_batch_size: wp.float64


@no_type_check
@wp.func
def _member_properties(
    box: wp.int32,
    slot: wp.int32,
    state: Cohorts,
    density: wp.array(dtype=wp.float64),
    race: Race,
):
    """Calculate wet member mass (kg) and volume-equivalent radius (m)."""
    if race.status[box] != 0 or state.count[box, slot] <= wp.float64(0.0):
        return
    mass = wp.float64(0.0)
    volume = wp.float64(0.0)
    for material in range(density.shape[0]):
        component = state.mass[box, slot, material]
        mass += component
        volume += component / density[material]
    radius = wp.cbrt(volume / _SPHERE)
    if (
        not wp.isfinite(mass)
        or not wp.isfinite(radius)
        or radius <= wp.float64(0.0)
    ):
        wp.atomic_min(race.status, box, -3)
        return
    race.wet_mass[box, slot] = mass
    race.radius[box, slot] = radius


@no_type_check
@wp.kernel
def member_properties(
    state: Cohorts, density: wp.array(dtype=wp.float64), race: Race
):
    """Calculate wet member mass (kg) and volume-equivalent radius (m)."""
    box, slot = wp.tid()
    _member_properties(box, slot, state, density, race)


@no_type_check
@wp.func
def _admit_pairs(
    box: wp.int32,
    state: Cohorts,
    race: Race,
    pair_budget: wp.int64,
    density_override: wp.float64,
):
    """Bound the live upper triangle and obtain its settling density."""
    if race.status[box] != 0:
        return
    population = wp.float64(0.0)
    live = wp.int64(0)
    end = int(0)
    density_sum = wp.float64(0.0)
    for row in range(race.subgroup_count.shape[1]):
        race.subgroup_count[box, row] = wp.float64(0.0)
    for slot in range(state.count.shape[1]):
        if state.count[box, slot] > wp.float64(0.0):
            if state.origin[box, slot] >= 0:
                race.subgroup_count[box, state.subgroup[box, slot]] += (
                    state.count[box, slot]
                )
            population += state.count[box, slot]
            end = slot + 1
            live += wp.int64(1)
            if density_override < wp.float64(0.0):
                radius = race.radius[box, slot]
                density_sum += race.wet_mass[box, slot] / (
                    _SPHERE * radius * radius * radius
                )
    if live * (live + wp.int64(1)) // wp.int64(2) > pair_budget:
        race.status[box] = -2
        return
    race.extent[box] = end if population > wp.float64(1.0) else 0
    race.settling_density[box] = density_override
    if density_override < wp.float64(0.0) and live > wp.int64(0):
        race.settling_density[box] = density_sum / wp.float64(live)


@no_type_check
@wp.kernel
def admit_pairs(
    state: Cohorts,
    race: Race,
    pair_budget: wp.int64,
    density_override: wp.float64,
):
    """Bound the live upper triangle and obtain its settling density."""
    box = wp.tid()
    _admit_pairs(box, state, race, pair_budget, density_override)


@wp.func
def _event_weight(
    first_count: wp.float64, second_count: wp.float64, same: wp.bool
):
    """Physical collision multiplicity consumed by one selected packet event."""
    if same:
        return wp.min(wp.float64(1.0), first_count * wp.float64(0.5))
    return wp.min(wp.float64(1.0), wp.min(first_count, second_count))


@no_type_check
@wp.func
def _packet_weight(
    first_count: wp.float64,
    second_count: wp.float64,
    same: wp.bool,
    cap: wp.float64,
):
    """Use the same bounded transfer for both selection and parent debit."""
    if cap <= wp.float64(1.0):
        return _event_weight(first_count, second_count, same)
    available = wp.min(first_count, second_count)
    if same:
        available = first_count * wp.float64(0.5)
    if available < wp.float64(1.0):
        return available
    return wp.min(cap, wp.floor(available))


@no_type_check
@wp.func
def _scaled_pair_rate(
    kernel: wp.float64,
    first_count: wp.float64,
    second_count: wp.float64,
    volume: wp.float64,
):
    """Scale a material kernel by two physical counts and parcel volume.

    The ordinary calculation scales the larger weight by parcel volume. When
    an intermediate overflows or underflows, log scaling recovers a finite
    representable product across the extended fp64 input range.

    Args:
        kernel: Brownian or other material collision kernel (m³/s).
        first_count: First nonnegative count factor.
        second_count: Second nonnegative count factor.
        volume: Positive parcel air volume (m³).

    Returns:
        Scaled pair rate (s⁻¹).
    """
    if (
        kernel <= wp.float64(0.0)
        or first_count == wp.float64(0.0)
        or second_count == wp.float64(0.0)
    ):
        return kernel if kernel < wp.float64(0.0) else wp.float64(0.0)
    smaller_count = wp.min(first_count, second_count)
    larger_count = wp.max(first_count, second_count)
    result = kernel * (larger_count / volume) * smaller_count
    if not wp.isfinite(result) or result == wp.float64(0.0):
        result = wp.exp(
            wp.log(kernel)
            + wp.log(smaller_count)
            + (wp.log(larger_count) - wp.log(volume))
        )
    return result


@no_type_check
@wp.func
def _propensity(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    state: Cohorts,
    race: Race,
    forcing: Forcing,
    mask: wp.int32,
    capture: CaptureData,
    use_optimized: wp.int32,
):
    """Return this unordered cohort pair's event intensity (s⁻¹)."""
    first_count = state.count[box, first]
    second_count = state.count[box, second]
    if second_count <= wp.float64(0.0):
        return wp.float64(0.0)
    same = first == second
    multiplicity = _packet_weight(
        first_count, second_count, same, forcing.max_batch_size
    )
    first_weight = wp.min(first_count, second_count) / multiplicity
    second_weight = wp.max(first_count, second_count)
    if same:
        first_weight *= wp.float64(0.5)
    common_subgroup = (
        state.origin[box, first] >= 0
        and state.origin[box, second] >= 0
        and state.subgroup[box, first] == state.subgroup[box, second]
    )
    if common_subgroup or same:
        represented = first_count
        if common_subgroup:
            represented = race.subgroup_count[box, state.subgroup[box, first]]
        if represented <= wp.float64(1.0):
            return wp.float64(0.0)
        first_weight *= (represented - wp.float64(1.0)) / represented
    rate = pair_statistical_rate_for_mode(
        mask,
        race.radius[box, first],
        race.radius[box, second],
        race.wet_mass[box, first],
        race.wet_mass[box, second],
        wp.float64(state.charge[box, first]),
        wp.float64(state.charge[box, second]),
        forcing.temperature[box],
        forcing.pressure[box],
        forcing.dissipation[box],
        forcing.fluid_density[box],
        race.settling_density[box],
        capture,
        use_optimized,
    )
    return _scaled_pair_rate(
        rate, first_weight, second_weight, forcing.volume[box]
    )


@no_type_check
@wp.func
def _row_hazards(
    box: wp.int32,
    first: wp.int32,
    state: Cohorts,
    race: Race,
    forcing: Forcing,
    mask: wp.int32,
    capture: CaptureData,
    use_optimized: wp.int32,
):
    """Sum exact upper-triangle intensities using one worker per live row."""
    if race.status[box] != 0:
        return
    total = wp.float64(0.0)
    if state.count[box, first] > wp.float64(0.0):
        for second in range(first, race.extent[box]):
            term = _propensity(
                box,
                first,
                second,
                state,
                race,
                forcing,
                mask,
                capture,
                use_optimized,
            )
            if not wp.isfinite(term) or term < wp.float64(0.0):
                wp.atomic_min(race.status, box, -3)
                return
            total += term
    race.row_rate[box, first] = total


@no_type_check
@wp.kernel
def row_hazards(
    state: Cohorts,
    race: Race,
    forcing: Forcing,
    mask: wp.int32,
    capture: CaptureData,
    use_optimized: wp.int32,
):
    """Sum exact upper-triangle intensities using one worker per live row."""
    box, first = wp.tid()
    _row_hazards(box, first, state, race, forcing, mask, capture, use_optimized)


@no_type_check
@wp.func
def _sum_hazards(box: wp.int32, race: Race):
    """Sum rows in physical slot order, retaining one intensity per parcel."""
    if race.status[box] != 0:
        return
    total = wp.float64(0.0)
    for first in range(race.extent[box]):
        total += race.row_rate[box, first]
    if not wp.isfinite(total):
        race.status[box] = -3
        return
    race.rate[box] = total


@no_type_check
@wp.kernel
def sum_hazards(race: Race):
    """Sum rows in physical slot order, retaining one intensity per parcel."""
    box = wp.tid()
    _sum_hazards(box, race)


@wp.func
def _ticket(key: wp.uint64, counter: wp.uint64):
    """Return one open-interval uniform from a box-local SplitMix64 counter."""
    bits = key + (counter + wp.uint64(1)) * _GOLDEN
    bits = (bits ^ (bits >> wp.uint64(30))) * _MIX_FIRST
    bits = (bits ^ (bits >> wp.uint64(27))) * _MIX_SECOND
    bits = bits ^ (bits >> wp.uint64(31))
    return (wp.float64(bits >> wp.uint64(12)) + wp.float64(0.5)) / wp.float64(
        4503599627370496.0
    )


@no_type_check
@wp.func
def _select_pair(
    box: wp.int32,
    target: wp.float64,
    state: Cohorts,
    race: Race,
    forcing: Forcing,
    mask: wp.int32,
    capture: CaptureData,
    use_optimized: wp.int32,
):
    """Invert the ordered row and pair CDFs at one event-rate threshold."""
    first = int(-1)
    row_start = wp.float64(0.0)
    target_in_row = wp.float64(0.0)
    for slot in range(race.extent[box]):
        row_rate = race.row_rate[box, slot]
        if row_rate > wp.float64(0.0):
            first = slot
            target_in_row = target - row_start
            row_start += row_rate
            if target < row_start:
                break
    second = int(-1)
    cumulative = wp.float64(0.0)
    if first >= 0:
        for slot in range(first, race.extent[box]):
            term = _propensity(
                box,
                first,
                slot,
                state,
                race,
                forcing,
                mask,
                capture,
                use_optimized,
            )
            if term > wp.float64(0.0):
                second = slot
                cumulative += term
                if target_in_row < cumulative:
                    break
    return first, second


@no_type_check
@wp.func
def _debit_packet(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    state: Cohorts,
    transfer: wp.float64,
):
    """Debit both parent legs, returning a negative value on precision loss."""
    # Two debits are necessary for a self-pair. A single subtraction of
    # twice the transfer can mask a unit collision below fp64 resolution.
    for parent in range(2):
        slot = first if parent == 0 else second
        old_count = state.count[box, slot]
        remaining = old_count - transfer
        actual = old_count - remaining
        if actual <= wp.float64(0.0) or (
            wp.abs(actual - transfer) > _DEBIT_TOLERANCE * transfer
        ):
            return wp.float64(-1.0)
        state.count[box, slot] = remaining
    return transfer


@no_type_check
@wp.func
def _debit(box: wp.int32, first: wp.int32, second: wp.int32, state: Cohorts):
    """Debit the selected parents and return the physical collision count.

    A negative result marks a parent decrement below fp64 resolution.
    """
    first_count = state.count[box, first]
    second_count = state.count[box, second]
    transfer = _event_weight(first_count, second_count, first == second)
    return _debit_packet(box, first, second, state, transfer)


@no_type_check
@wp.func
def _compact_masses(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    daughter: wp.int32,
    state: Cohorts,
    extent: wp.int32,
):
    """Pack surviving masses in order and append the species-wise sum (kg)."""
    for material in range(state.mass.shape[2]):
        total_mass = (
            state.mass[box, first, material] + state.mass[box, second, material]
        )
        if not wp.isfinite(total_mass):
            return False
        destination = int(0)
        start = extent if daughter == extent else 0
        for slot in range(start, extent):
            if state.count[box, slot] > wp.float64(0.0):
                if slot != destination:
                    state.mass[box, destination, material] = state.mass[
                        box, slot, material
                    ]
                destination += 1
        state.mass[box, daughter, material] = total_mass
    return True


@no_type_check
@wp.func
def _charge_fits(first_charge: wp.int64, second_charge: wp.int64):
    """Check integer addition bounds before calculating the daughter charge."""
    if second_charge > wp.int64(0):
        if first_charge > _MAX_CHARGE - second_charge:
            return False
    if second_charge < wp.int64(0):
        if first_charge < _MIN_CHARGE - second_charge:
            return False
    return True


@no_type_check
@wp.func
def _insert_daughter(
    box: wp.int32,
    first: wp.int32,
    second: wp.int32,
    transfer: wp.float64,
    state: Cohorts,
    extent: wp.int32,
):
    """Keep survivor order stable and append one immediately eligible product.

    Returns a zero status on success, or a negative code for a capacity,
    charge or species-mass failure within the staged update.
    """
    daughter = extent
    if state.count[box, first] == wp.float64(0.0):
        daughter -= 1
    if second != first and state.count[box, second] == wp.float64(0.0):
        daughter -= 1
    if daughter >= state.count.shape[1]:
        return int(-2)
    first_charge = state.charge[box, first]
    second_charge = state.charge[box, second]
    if not _charge_fits(first_charge, second_charge):
        return int(-7)
    daughter_charge = first_charge + second_charge
    if not _compact_masses(box, first, second, daughter, state, extent):
        return int(-3)
    destination = int(0)
    start = extent if daughter == extent else 0
    for slot in range(start, extent):
        if state.count[box, slot] > wp.float64(0.0):
            if slot != destination:
                state.charge[box, destination] = state.charge[box, slot]
                state.origin[box, destination] = state.origin[box, slot]
                state.subgroup[box, destination] = state.subgroup[box, slot]
                state.count[box, destination] = state.count[box, slot]
            destination += 1
    for slot in range(daughter + 1, extent):
        state.count[box, slot] = wp.float64(0.0)
    state.charge[box, daughter] = daughter_charge
    state.origin[box, daughter] = -1
    state.subgroup[box, daughter] = -1
    state.count[box, daughter] = transfer
    return int(0)


@no_type_check
@wp.func
def _wait_for_event(
    box: wp.int32,
    race: Race,
    key: wp.uint64,
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
):
    """Consume the waiting ticket; reject work or mark a completed time span."""
    rate = race.rate[box]
    if rate == wp.float64(0.0):
        race.status[box] = 1
        return wp.float64(0.0)
    cursor = counter[box]
    if cursor == _COUNTER_LIMIT:
        race.status[box] = -4
        return wp.float64(0.0)
    wait_uniform = _ticket(key, cursor)
    cursor += wp.uint64(1)
    # The waiting CDF is inverted with the same ticket convention as CPU.
    delay = -wp.log(wp.float64(1.0) - wait_uniform) / rate
    if delay > duration - race.elapsed[box]:
        counter[box] = cursor
        race.status[box] = 1
        return wp.float64(0.0)
    if cursor == _COUNTER_LIMIT:
        race.status[box] = -4
        return wp.float64(0.0)
    if (
        delay <= wp.float64(0.0)
        or delay + race.elapsed[box] == race.elapsed[box]
    ):
        race.status[box] = -5
        return wp.float64(0.0)
    counter[box] = cursor
    return delay


@no_type_check
@wp.func
def _select_and_collide(
    box: wp.int32,
    state: Cohorts,
    race: Race,
    forcing: Forcing,
    mask: wp.int32,
    capture: CaptureData,
    use_optimized: wp.int32,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
):
    """Advance one Gillespie race per box, conserving wet material and charge.

    Only staged arrays are writable. A positive status finishes this parcel;
    negative codes reject the enclosing transaction without publishing a draw.
    """
    if race.status[box] != 0:
        return
    delay = _wait_for_event(box, race, key[box], counter, duration)
    if race.status[box] != 0:
        return
    if race.events[box] >= max_events:
        race.status[box] = -1
        return
    cursor = counter[box]
    target = _ticket(key[box], cursor) * race.rate[box]
    first, second = _select_pair(
        box, target, state, race, forcing, mask, capture, use_optimized
    )
    if second < 0:
        race.status[box] = -3
        return
    transfer = _packet_weight(
        state.count[box, first],
        state.count[box, second],
        first == second,
        forcing.max_batch_size,
    )
    transfer = _debit_packet(box, first, second, state, transfer)
    if transfer <= wp.float64(0.0):
        race.status[box] = -5
        return
    result = _insert_daughter(
        box, first, second, transfer, state, race.extent[box]
    )
    if result != 0:
        race.status[box] = result
        return
    race.events[box] += 1
    race.elapsed[box] += delay
    counter[box] = cursor + wp.uint64(1)
    if race.elapsed[box] >= duration:
        race.status[box] = 1


@no_type_check
@wp.kernel
def select_and_collide(
    state: Cohorts,
    race: Race,
    forcing: Forcing,
    mask: wp.int32,
    capture: CaptureData,
    use_optimized: wp.int32,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
):
    """Advance one Gillespie event per box with charge and mass closure."""
    box = wp.tid()
    _select_and_collide(
        box,
        state,
        race,
        forcing,
        mask,
        capture,
        use_optimized,
        key,
        counter,
        duration,
        max_events,
    )


@wp.kernel
def validate_forcing(forcing: Forcing, status: wp.array(dtype=wp.int32)):
    """Reject nonphysical or nonfinite parcel forcing before sampling."""
    box = wp.tid()
    if (
        not wp.isfinite(forcing.temperature[box])
        or forcing.temperature[box] <= wp.float64(0.0)
        or not wp.isfinite(forcing.pressure[box])
        or forcing.pressure[box] <= wp.float64(0.0)
        or not wp.isfinite(forcing.dissipation[box])
        or forcing.dissipation[box] < wp.float64(0.0)
        or not wp.isfinite(forcing.fluid_density[box])
        or forcing.fluid_density[box] <= wp.float64(0.0)
    ):
        status[box] = -6


@no_type_check
@wp.kernel
def run_statistical_races(
    state: Cohorts,
    density: wp.array(dtype=wp.float64),
    race: Race,
    forcing: Forcing,
    mask: wp.int32,
    capture: CaptureData,
    use_optimized: wp.int32,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    pair_budget: wp.int64,
    density_override: wp.float64,
):
    """Run bounded full-pair races without polling the host between events.

    One worker owns a parcel for the interval. The same ordered propensities
    and ticket draws as the parallel single-process sampler are used.
    """
    box = wp.tid()
    # Evaporation, ion capture and binomial loss can leave internal holes.
    # The race appends at its live extent and expects a compact prefix.
    destination = int(0)
    for slot in range(state.count.shape[1]):
        if state.count[box, slot] > wp.float64(0.0):
            if slot != destination:
                for material in range(state.mass.shape[2]):
                    state.mass[box, destination, material] = state.mass[
                        box, slot, material
                    ]
                state.count[box, destination] = state.count[box, slot]
                state.charge[box, destination] = state.charge[box, slot]
                state.origin[box, destination] = state.origin[box, slot]
                state.subgroup[box, destination] = state.subgroup[box, slot]
                state.count[box, slot] = wp.float64(0.0)
            destination += 1
    while race.status[box] == 0:
        for slot in range(state.count.shape[1]):
            _member_properties(box, slot, state, density, race)
        _admit_pairs(box, state, race, pair_budget, density_override)
        for first in range(race.extent[box]):
            _row_hazards(
                box, first, state, race, forcing, mask, capture, use_optimized
            )
        _sum_hazards(box, race)
        _select_and_collide(
            box,
            state,
            race,
            forcing,
            mask,
            capture,
            use_optimized,
            key,
            counter,
            duration,
            max_events,
        )
    if race.status[box] == 1:
        race.status[box] = 0
