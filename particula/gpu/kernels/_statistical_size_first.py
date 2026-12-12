"""Brownian size-stratified Poisson proposals for weighted cohort collisions."""

# mypy: disable-error-code="valid-type"

from typing import no_type_check

import warp as wp

from particula.gpu.dynamics.coagulation_funcs import brownian_kernel_pair_wp
from particula.gpu.dynamics.van_der_waals import CaptureData
from particula.gpu.kernels import _statistical_coagulation as exact
from particula.gpu.kernels._statistical_coagulation_rate import (
    _AIR_MOLAR_MASS,
    _GAS_CONSTANT,
    _REF_TEMPERATURE,
    _REF_VISCOSITY,
    _SUTHERLAND,
    _member_transport,
    dynamic_viscosity_wp,
    molecule_mean_free_path_wp,
)

BIN_COUNT = 32
TILE_SLOTS = 128
_LAST_FOUR = wp.constant(wp.uint64(2**64 - 5))
_BOUND_PAD = wp.constant(wp.float64(1.0 + 32.0 * 2.220446049250313e-16))


@wp.struct
class Envelope:
    """Size bin assignment, maxima, proposal CDF and per-box work counts."""

    bin_index: wp.array2d(dtype=wp.int32)
    # Columns hold candidate weight, radius, diffusivity, |g|, and speed.
    maxima: wp.array3d(dtype=wp.float64)
    cumulative: wp.array2d(dtype=wp.float64)
    proposals: wp.array(dtype=wp.int32)
    radius_range: wp.array2d(dtype=wp.float64)
    tile_prefix: wp.array3d(dtype=wp.float64)


@no_type_check
@wp.kernel
def reset_ranges(envelope: Envelope):
    """Reset bin maxima and parcel radius extrema before classifying cohorts."""
    box, group = wp.tid()
    for field in range(5):
        envelope.maxima[box, group, field] = wp.float64(0.0)
    if group == 0:
        envelope.radius_range[box, 0] = wp.float64(wp.inf)
        envelope.radius_range[box, 1] = wp.float64(0.0)


@no_type_check
@wp.kernel
def radius_bounds(race: exact.Race, envelope: Envelope):
    """Reduce occupied wet radii (m) without a serial cohort scan."""
    box, slot = wp.tid()
    if race.status[box] == 0 and slot < race.extent[box]:
        radius = race.radius[box, slot]
        wp.atomic_min(envelope.radius_range, box, 0, radius)
        wp.atomic_max(envelope.radius_range, box, 1, radius)


@no_type_check
@wp.kernel
def group_members(race: exact.Race, forcing: exact.Forcing, envelope: Envelope):
    """Evaluate transport per flank and reduce four maxima by wet size bin.

    Each term in the reciprocal Fuchs kernel decreases with radius, diffusion,
    absolute collection length and speed. Independent maxima therefore bound
    encounter rates even when members in a bin have different composition.
    """
    box, slot = wp.tid()
    if race.status[box] != 0 or slot >= race.extent[box]:
        return
    radius = race.radius[box, slot]
    low_log = wp.log(envelope.radius_range[box, 0])
    width = wp.log(envelope.radius_range[box, 1]) - low_log
    group = int(0)
    if width > wp.float64(0.0):
        position = wp.float64(BIN_COUNT) * (wp.log(radius) - low_log) / width
        group = wp.clamp(wp.int32(position), 0, BIN_COUNT - 1)
    envelope.bin_index[box, slot] = group
    temperature = forcing.temperature[box]
    viscosity = dynamic_viscosity_wp(
        temperature, _REF_VISCOSITY, _REF_TEMPERATURE, _SUTHERLAND
    )
    path = molecule_mean_free_path_wp(
        _AIR_MOLAR_MASS,
        temperature,
        forcing.pressure[box],
        viscosity,
        _GAS_CONSTANT,
    )
    diffusion, length, speed, settling = _member_transport(
        1,
        radius,
        race.wet_mass[box, slot],
        temperature,
        viscosity,
        path,
        wp.float64(0.0),
    )
    if (
        not wp.isfinite(diffusion)
        or not wp.isfinite(length)
        or not wp.isfinite(speed)
    ):
        wp.atomic_min(race.status, box, -3)
        return
    wp.atomic_max(envelope.maxima, box, group, 1, radius)
    wp.atomic_max(envelope.maxima, box, group, 2, diffusion)
    wp.atomic_max(envelope.maxima, box, group, 3, wp.abs(length))
    wp.atomic_max(envelope.maxima, box, group, 4, speed)


@no_type_check
@wp.kernel
def tile_weights(state: exact.Cohorts, race: exact.Race, envelope: Envelope):
    """Accumulate stable, within-bin proposal weights for 128-slot tiles."""
    box, group, tile = wp.tid()
    total = wp.float64(0.0)
    for slot in range(
        tile * TILE_SLOTS, wp.min((tile + 1) * TILE_SLOTS, race.extent[box])
    ):
        if envelope.bin_index[box, slot] == group:
            total += wp.max(state.count[box, slot], wp.float64(1.0))
    envelope.tile_prefix[box, group, tile] = total


@no_type_check
@wp.kernel
def prefix_tiles(envelope: Envelope):
    """Store each bin's ordered tile CDF and total candidate weight."""
    box, group = wp.tid()
    total = wp.float64(0.0)
    for tile in range(envelope.tile_prefix.shape[2]):
        total += envelope.tile_prefix[box, group, tile]
        envelope.tile_prefix[box, group, tile] = total
    envelope.maxima[box, group, 0] = total


@no_type_check
@wp.func
def _kernel_bound(
    envelope: Envelope, box: wp.int32, first: wp.int32, second: wp.int32
):
    """Bound the encounter rate (m³/s) of any members of two size bins."""
    return _BOUND_PAD * brownian_kernel_pair_wp(
        envelope.maxima[box, first, 1],
        envelope.maxima[box, second, 1],
        envelope.maxima[box, first, 2],
        envelope.maxima[box, second, 2],
        envelope.maxima[box, first, 3],
        envelope.maxima[box, second, 3],
        envelope.maxima[box, first, 4],
        envelope.maxima[box, second, 4],
        wp.float64(1.0),
    )


@no_type_check
@wp.kernel
def group_hazards(race: exact.Race, forcing: exact.Forcing, envelope: Envelope):
    """Evaluate up to 32² ordered size-bin proposal rates per parcel."""
    box, pair = wp.tid()
    if race.status[box] != 0:
        return
    first = pair // BIN_COUNT
    second = pair % BIN_COUNT
    first_weight = envelope.maxima[box, first, 0]
    second_weight = envelope.maxima[box, second, 0]
    rate = wp.float64(0.0)
    if first_weight > wp.float64(0.0) and second_weight > wp.float64(0.0):
        rate = exact._scaled_pair_rate(
            _kernel_bound(envelope, box, first, second),
            first_weight,
            second_weight,
            forcing.volume[box],
        )
    envelope.cumulative[box, pair] = rate


@no_type_check
@wp.kernel
def prefix_hazards(race: exact.Race, envelope: Envelope):
    """Build a row-major size-pair CDF and store its total proposal rate."""
    box = wp.tid()
    if race.status[box] != 0:
        return
    total = wp.float64(0.0)
    for pair in range(BIN_COUNT * BIN_COUNT):
        total += envelope.cumulative[box, pair]
        envelope.cumulative[box, pair] = total
    if not wp.isfinite(total) or total < wp.float64(0.0):
        race.status[box] = -3
    race.rate[box] = total


@no_type_check
@wp.func
def _select_bin_pair(envelope: Envelope, box: wp.int32, threshold: wp.float64):
    """Invert the ordered size-pair CDF, allowing for a rounded endpoint."""
    low = int(0)
    high = int(BIN_COUNT * BIN_COUNT - 1)
    # Fixed depth is sufficient for the 1024-entry monotone cumulative sum.
    for _level in range(10):
        center = (low + high) // 2
        if threshold < envelope.cumulative[box, center] or (
            threshold == envelope.cumulative[box, BIN_COUNT * BIN_COUNT - 1]
            and threshold == envelope.cumulative[box, center]
        ):
            high = center
        else:
            low = center + 1
    return low


@no_type_check
@wp.func
def _select_member(
    state: exact.Cohorts,
    envelope: Envelope,
    extent: wp.int32,
    box: wp.int32,
    group: wp.int32,
    uniform: wp.float64,
):
    """Sample an oriented flank inside a bin in stable physical slot order."""
    threshold = uniform * envelope.maxima[box, group, 0]
    low = int(0)
    high = envelope.tile_prefix.shape[2] - 1
    while low < high:
        center = (low + high) // 2
        end = envelope.tile_prefix[box, group, center]
        if threshold < end or (
            threshold == envelope.maxima[box, group, 0] and threshold == end
        ):
            high = center
        else:
            low = center + 1
    cumulative = wp.float64(0.0)
    if low > 0:
        cumulative = envelope.tile_prefix[box, group, low - 1]
    selected = int(-1)
    for slot in range(low * TILE_SLOTS, wp.min((low + 1) * TILE_SLOTS, extent)):
        if envelope.bin_index[box, slot] == group:
            selected = slot
            cumulative += wp.max(state.count[box, slot], wp.float64(1.0))
            if threshold < cumulative:
                break
    return selected


@no_type_check
@wp.func
def _draw_members(
    state: exact.Cohorts,
    race: exact.Race,
    envelope: Envelope,
    box: wp.int32,
    key: wp.uint64,
    cursor: wp.uint64,
):
    """Choose an ordered pair of size bins, then one physical cohort in each."""
    target = exact._ticket(key, cursor) * race.rate[box]
    pair = _select_bin_pair(envelope, box, target)
    first_bin = pair // BIN_COUNT
    second_bin = pair % BIN_COUNT
    first = _select_member(
        state,
        envelope,
        race.extent[box],
        box,
        first_bin,
        exact._ticket(key, cursor + wp.uint64(1)),
    )
    second = _select_member(
        state,
        envelope,
        race.extent[box],
        box,
        second_bin,
        exact._ticket(key, cursor + wp.uint64(2)),
    )
    return first, second, first_bin, second_bin


@no_type_check
@wp.func
def _try_candidate(
    state: exact.Cohorts,
    race: exact.Race,
    forcing: exact.Forcing,
    envelope: Envelope,
    box: wp.int32,
    key: wp.uint64,
    cursor: wp.uint64,
    max_events: wp.int32,
    capture: CaptureData,
):
    """Thin an ordered proposal with the finite-population physical pair law."""
    first, second, first_bin, second_bin = _draw_members(
        state, race, envelope, box, key, cursor
    )
    if first < 0 or second < 0:
        return int(-3)
    upper = exact._scaled_pair_rate(
        _kernel_bound(envelope, box, first_bin, second_bin),
        wp.max(state.count[box, first], wp.float64(1.0)),
        wp.max(state.count[box, second], wp.float64(1.0)),
        forcing.volume[box],
    )
    target = exact._propensity(
        box, first, second, state, race, forcing, 1, capture, wp.int32(0)
    )
    if first != second:
        target *= wp.float64(0.5)
    if (
        not wp.isfinite(target)
        or target < wp.float64(0.0)
        or target > upper
        or upper <= wp.float64(0.0)
    ):
        return int(-3)
    if exact._ticket(key, cursor + wp.uint64(3)) >= target / upper:
        return int(0)
    if race.events[box] >= max_events:
        return int(-1)
    transfer = exact._debit(box, first, second, state)
    if transfer <= wp.float64(0.0):
        return int(-5)
    status = exact._insert_daughter(
        box, first, second, transfer, state, race.extent[box]
    )
    if status != 0:
        return status
    race.events[box] += 1
    return int(1)


@no_type_check
@wp.kernel
def thin_until_collision(
    state: exact.Cohorts,
    race: exact.Race,
    forcing: exact.Forcing,
    envelope: Envelope,
    key: wp.array(dtype=wp.uint64),
    counter: wp.array(dtype=wp.uint64),
    duration: wp.float64,
    max_events: wp.int32,
    max_proposals: wp.int32,
    capture: CaptureData,
):
    """Reuse the envelope until a real product changes the size bins."""
    box = wp.tid()
    while race.status[box] == 0:
        delay = exact._wait_for_event(box, race, key[box], counter, duration)
        if race.status[box] != 0:
            return
        if envelope.proposals[box] >= max_proposals:
            race.status[box] = -8
            return
        cursor = counter[box]
        if cursor > _LAST_FOUR:
            race.status[box] = -4
            return
        result = _try_candidate(
            state,
            race,
            forcing,
            envelope,
            box,
            key[box],
            cursor,
            max_events,
            capture,
        )
        if result < 0:
            race.status[box] = result
            return
        envelope.proposals[box] += 1
        counter[box] = cursor + wp.uint64(4)
        race.elapsed[box] += delay
        if race.elapsed[box] >= duration:
            race.status[box] = 1
        if result > 0:
            return


@no_type_check
@wp.kernel
def live_extents(state: exact.Cohorts, extent: wp.array(dtype=wp.int32)):
    """Read the occupied prefix length per box after the staged update."""
    box = wp.tid()
    low = int(0)
    high = state.count.shape[1]
    while low < high:
        center = low + (high - low) // 2
        if state.count[box, center] > wp.float64(0.0):
            low = center + 1
        else:
            high = center
    extent[box] = low
