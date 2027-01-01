"""Provide fixed-capacity direct Warp exhaustion helpers.

This concrete-module-only boundary consumes already-resolved per-box release
counts. It has no policy resolution, CPU fallback, host particle transfer,
resizing, or runnable wrapper. Callers own every particle-scale planning and
diagnostic buffer. Read-only preflight precedes planning; planning can replace
documented buffer contents, and one commit launches only after every box passes
its diagnostics.

The planner uses a deterministic bitonic sorting network and a linear
equal-weight interval sweep. Sorting costs ``O(B * N * log2(N)**2)``
compare-exchanges; all other planning and commit work costs ``O(B * N * S)``.
The caller supplies its entire particle-scale scratch footprint through
:class:`ResamplingBuffers`.

The concrete-only volume scaling representative-volume helper validates all
caller-owned
State before writing its diagnostic or scaling selected rows. It writes the
resolved requested factor for selected rows and ``1.0`` otherwise. It has no
package export, policy, transfer, resizing, or runnable integration; callers
own device placement and explicitly synchronize before observing results.

Direct and prepared entry points require explicit particle-resolved metadata.
Untagged, discrete, and continuous-PDF populations reject before payload access.
Prepared records pin native validation and workspace allocation in setup.
Enqueue dispatches retained device work only, without repeated host
metadata validation, readback, allocation, transfer, synchronization, lookup,
rebinding, or recovery. Its established device-side dynamic validation runs
against retained references. Rejection is pre-writer; rollback is not promised
after a writer launches.
"""

# mypy: disable-error-code="valid-type, misc, operator"

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np

try:
    import warp as wp
except ImportError as exc:  # pragma: no cover - guarded by Warp tests
    raise ImportError(
        "Warp is required for GPU exhaustion helpers. "
        "Install with: pip install warp-lang"
    ) from exc

from particula.execution.particle_field_kernels import (
    _FULL_PRODUCT,
    _MAX_PARTIALS,
    _accumulate,
    _add_weighted,
    _fma,
    _lost_product_bits,
    _Partials,
    _sum_with_error,
)
from particula.gpu.kernels._population_validation import _scan_population
from particula.gpu.kernels.environment import _is_warp_array_like
from particula.gpu.population_metadata import (
    particle_distribution_code,
)

PLANNING_SUCCESS = 0
PLANNING_EXACT_INVENTORY_FAILURE = 1
PLANNING_RADIUS_CUBED_FAILURE = 2
PLANNING_MEAN_RADIUS_FAILURE = 3
PLANNING_SURFACE_FAILURE = 4
PLANNING_DIVERSITY_FAILURE = 5
PLANNING_NONFINITE_FAILURE = 6

_PI = wp.constant(wp.float64(np.pi))
# Pin binary64 values here. Inline kernel literals round through float32.
_CHARGE_RTOL = wp.constant(wp.float64(1e-12))
_CHARGE_ATOL = wp.constant(wp.float64(1e-30))
_CHARGE_ROUNDOFF = wp.constant(wp.float64(4 * np.finfo(float).eps))
_HALF_MAX = wp.constant(wp.float64(np.finfo(float).max / 2))
_MAX_MASS = wp.constant(wp.float64(np.finfo(float).max))
# Scaling by 2^-64 keeps the overflow midpoint and partial sums finite.
# The scaled midpoint is 2^960 - 2^906.
_MASS_SCALE = wp.constant(wp.float64(2.0**-64))
_SCALED_LIMIT = wp.constant(wp.float64(2.0**960))
_SCALED_HALF_STEP = wp.constant(wp.float64(2.0**906))
_LEAST_SUBNORMAL = wp.constant(wp.float64(2.0**-1074))
_BELOW_ONE = wp.constant(wp.float64(np.nextafter(1.0, 0.0)))


@dataclass(frozen=True)
class ResamplingBuffers:
    """Hold caller-owned fixed-shape Warp storage for resampling.

    The record is concrete-module-only and does not bind a reusable CPU plan
    to particle state. Every field must be a distinct, same-device Warp array
    with the shape implied by particle boxes ``B``, capacity ``N``, and species
    count ``S``. Successful nonzero-demand planning initializes every output
    and scratch lane deterministically; zero-demand buffer lanes are unchanged.

    Attributes:
        retained_counts: ``int32`` array shaped ``(B,)`` of planned retained
            active slots.
        released_counts: ``int32`` array shaped ``(B,)`` of planned releases.
        retained_indices: ``int32`` array shaped ``(B, N)`` of retained
            original slot indices, with unused lanes set to ``-1``.
        released_indices: ``int32`` array shaped ``(B, N)`` of released
            original slot indices, with unused lanes set to ``-1``.
        sorted_indices: ``int32`` array shaped ``(B, N)`` used for the sorted
            source sequence, with unused lanes set to ``-1``.
        replacement_masses: ``float64`` array shaped ``(B, N, S)`` containing
            planned per-particle species masses; unused rows are zero.
        replacement_concentration: ``float64`` array shaped ``(B, N)`` of
            planned concentrations; unused lanes are zero.
        replacement_charge: ``float64`` array shaped ``(B, N)`` of planned
            charges; unused lanes are zero.
        source_radii: ``float64`` array shaped ``(B, N)`` for planning radii.
        radius_cubed_relative_error: ``float64`` array shaped ``(B,)`` of
            radius-cubed diagnostic errors.
        mean_radius_relative_error: ``float64`` array shaped ``(B,)`` of
            mean-radius diagnostic errors.
        surface_relative_error: ``float64`` array shaped ``(B,)`` of surface
            area diagnostic errors.
        diversity_absolute_error: ``float64`` array shaped ``(B,)`` of
            Riemer-diversity diagnostic errors.
        planning_status: ``int32`` array shaped ``(B,)`` with ``0`` for
            success, ``1`` for inventory failure, ``2`` through ``5`` for
            radius-cubed, mean-radius, surface, and diversity failures, and
            ``6`` for non-finite planning results.
    """

    retained_counts: Any
    released_counts: Any
    retained_indices: Any
    released_indices: Any
    sorted_indices: Any
    replacement_masses: Any
    replacement_concentration: Any
    replacement_charge: Any
    source_radii: Any
    radius_cubed_relative_error: Any
    mean_radius_relative_error: Any
    surface_relative_error: Any
    diversity_absolute_error: Any
    planning_status: Any


@wp.func
def _radius(
    masses: wp.array3d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    box: Any,
    particle: Any,
    species_count: Any,
) -> wp.float64:
    volume = wp.float64(0.0)
    for species in range(species_count):
        volume += masses[box, particle, species] / density[species]
    return wp.pow(
        wp.float64(3.0) * volume / (wp.float64(4.0) * _PI),
        wp.float64(1.0) / wp.float64(3.0),
    )


@wp.func
def _less_source(
    masses: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    source_radii: wp.array2d(dtype=wp.float64),
    box: Any,
    left: Any,
    right: Any,
    species_count: Any,
) -> bool:
    """Compare the CPU resampling key, including original index tie breaking."""
    if left < 0:
        return False
    if right < 0:
        return True
    left_radius = source_radii[box, left]
    right_radius = source_radii[box, right]
    if left_radius != right_radius:
        return left_radius < right_radius
    left_total = wp.float64(0.0)
    right_total = wp.float64(0.0)
    for species in range(species_count):
        left_total += masses[box, left, species]
        right_total += masses[box, right, species]
    for species in range(species_count):
        left_fraction = masses[box, left, species] / left_total
        right_fraction = masses[box, right, species] / right_total
        if left_fraction != right_fraction:
            return left_fraction < right_fraction
    if charge[box, left] != charge[box, right]:
        return charge[box, left] < charge[box, right]
    return left < right


@wp.func
def _riemer_diversity_scattered(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    indices: wp.array2d(dtype=wp.int32),
    box: Any,
    count: Any,
    species_count: Any,
) -> wp.float64:
    """Compute Riemer diversity over an indexed active source sequence."""
    total_mass = wp.float64(0.0)
    for item in range(count):
        particle = indices[box, item]
        particle_mass = wp.float64(0.0)
        for species in range(species_count):
            particle_mass += masses[box, particle, species]
        total_mass += concentration[box, particle] * particle_mass
    if not wp.isfinite(total_mass) or total_mass <= 0.0:
        return wp.float64(0.0)

    entropy = wp.float64(0.0)
    for item in range(count):
        particle = indices[box, item]
        particle_mass = wp.float64(0.0)
        for species in range(species_count):
            particle_mass += masses[box, particle, species]
        represented_mass = concentration[box, particle] * particle_mass
        if represented_mass <= 0.0:
            continue
        particle_fraction = represented_mass / total_mass
        if particle_fraction <= 0.0:
            continue
        per_particle_entropy = wp.float64(0.0)
        for species in range(species_count):
            species_mass = masses[box, particle, species]
            if species_mass <= 0.0 or particle_mass <= 0.0:
                continue
            species_fraction = species_mass / particle_mass
            if species_fraction > 0.0:
                per_particle_entropy -= species_fraction * wp.log(
                    species_fraction
                )
        entropy += particle_fraction * per_particle_entropy
    if not wp.isfinite(entropy):
        return wp.float64(0.0)
    return wp.exp(entropy)


@wp.func
def _riemer_diversity_dense(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    box: Any,
    count: Any,
    species_count: Any,
) -> wp.float64:
    """Compute Riemer diversity over a dense replacement prefix."""
    total_mass = wp.float64(0.0)
    for item in range(count):
        particle_mass = wp.float64(0.0)
        for species in range(species_count):
            particle_mass += masses[box, item, species]
        total_mass += concentration[box, item] * particle_mass
    if not wp.isfinite(total_mass) or total_mass <= 0.0:
        return wp.float64(0.0)

    entropy = wp.float64(0.0)
    for item in range(count):
        particle_mass = wp.float64(0.0)
        for species in range(species_count):
            particle_mass += masses[box, item, species]
        represented_mass = concentration[box, item] * particle_mass
        if represented_mass <= 0.0:
            continue
        particle_fraction = represented_mass / total_mass
        if particle_fraction <= 0.0:
            continue
        per_particle_entropy = wp.float64(0.0)
        for species in range(species_count):
            species_mass = masses[box, item, species]
            if species_mass <= 0.0 or particle_mass <= 0.0:
                continue
            species_fraction = species_mass / particle_mass
            if species_fraction > 0.0:
                per_particle_entropy -= species_fraction * wp.log(
                    species_fraction
                )
        entropy += particle_fraction * per_particle_entropy
    if not wp.isfinite(entropy):
        return wp.float64(0.0)
    return wp.exp(entropy)


@wp.func
def _lane_read(
    primary: wp.array2d(dtype=wp.int32),
    secondary: wp.array2d(dtype=wp.int32),
    box: Any,
    lane: Any,
    primary_size: Any,
) -> int:
    """Read one logical sort lane from the combined index workspace."""
    if lane < primary_size:
        return primary[box, lane]
    return secondary[box, lane - primary_size]


@wp.func
def _lane_write(
    primary: wp.array2d(dtype=wp.int32),
    secondary: wp.array2d(dtype=wp.int32),
    box: Any,
    lane: Any,
    primary_size: Any,
    value: Any,
) -> None:
    """Write one logical sort lane into the combined index workspace."""
    if lane < primary_size:
        primary[box, lane] = value
    else:
        secondary[box, lane - primary_size] = value


@wp.kernel
def _scan_particle_values(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
) -> None:
    """Perform one read-only physical-state validation scan."""
    box, particle, species = wp.tid()
    if (
        not wp.isfinite(masses[box, particle, species])
        or masses[box, particle, species] < 0.0
    ):
        wp.atomic_add(invalid, 0, 1)
    if particle == 0 and (not wp.isfinite(volume[box]) or volume[box] <= 0.0):
        wp.atomic_add(invalid, 0, 1)
    if species == 0:
        if (
            not wp.isfinite(concentration[box, particle])
            or concentration[box, particle] < 0.0
        ):
            wp.atomic_add(invalid, 0, 1)
        if not wp.isfinite(charge[box, particle]):
            wp.atomic_add(invalid, 0, 1)
        if concentration[box, particle] == 0.0:
            if charge[box, particle] != 0.0:
                wp.atomic_add(invalid, 0, 1)


@wp.kernel
def _scan_density(
    density: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
) -> None:
    """Validate global density when a batch has no particle rows."""
    density_index = wp.tid()
    if not wp.isfinite(density[density_index]) or density[density_index] <= 0.0:
        wp.atomic_add(invalid, 0, 1)


@wp.kernel
def _scan_slot_state(
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
) -> None:
    """Validate inactive literal-zero state and active material volume."""
    box, particle = wp.tid()
    material_volume = wp.float64(0.0)
    any_mass = wp.float64(0.0)
    for species in range(density.shape[0]):
        material_volume += masses[box, particle, species] / density[species]
        any_mass += masses[box, particle, species]
    if concentration[box, particle] == 0.0 and any_mass != 0.0:
        wp.atomic_add(invalid, 0, 1)
    if concentration[box, particle] > 0.0 and (
        not wp.isfinite(material_volume) or material_volume <= 0.0
    ):
        wp.atomic_add(invalid, 0, 1)


@wp.kernel
def _validate_counts(
    concentration: wp.array2d(dtype=wp.float64),
    counts: wp.array(dtype=wp.int32),
    invalid: wp.array(dtype=wp.int32),
) -> None:
    """Validate each resolved nonzero release demand against active capacity."""
    box = cast(int, wp.tid())
    active = int(0)
    for particle in range(concentration.shape[1]):
        if concentration[box, particle] > 0.0:
            active += 1
    if counts[box] < 0 or (counts[box] != 0 and counts[box] >= active):
        wp.atomic_add(invalid, 0, 1)


@wp.func
def _accumulate_inventory(
    total: wp.float64, correction: wp.float64, term: wp.float64
):
    """Use Neumaier summation for long source and replacement ledgers."""
    updated = total + term
    if wp.abs(total) >= wp.abs(term):  # type: ignore[operator]
        correction += (total - updated) + term
    else:
        correction += (term - updated) + total
    return updated, correction


@wp.func
def _fit_survivor_mass_range(
    means: wp.array3d(dtype=wp.float64),
    box: int,
    kept: int,
    count: wp.float64,
    threshold: wp.float64,
):
    """Match the native bounded correction using the Warp species ledger."""
    for species in range(means.shape[2]):
        for attempt in range(4):
            total = wp.float64(0.0)
            correction = wp.float64(0.0)
            largest = int(0)
            for item in range(kept):
                value = means[box, item, species]
                if value > means[box, largest, species]:
                    largest = item
                total, correction = _accumulate_inventory(
                    total, correction, value * count
                )
            if wp.isfinite(total + correction):
                break
            # These contributors are normal. Multiplication by 1 - 2^-53
            # rounds to the immediately preceding binary64 value.
            if attempt == 0:
                means[box, largest, species] *= _BELOW_ONE
            else:
                for item in range(kept):
                    if means[box, item, species] >= threshold / count:
                        means[box, item, species] *= _BELOW_ONE


@wp.func
def _resolve_midpoint(total: wp.float64, low: wp.float64, tail: wp.float64):
    """Break a rounded tie using only the sign of the remaining tail."""
    # At a midpoint the residual is exactly half the gap to the next
    # float in its direction. A tail of the same sign breaks that tie.
    if (low > 0.0 and tail > 0.0) or (low < 0.0 and tail < 0.0):
        gap = low + low
        neighbor = total + gap
        if neighbor - total == gap:
            return neighbor
    return total


@wp.func
def _fold_sum(total: wp.float64, low: wp.float64, tail: wp.float64):
    """Combine overlapping parts while retaining both signed residuals."""
    total, low = _sum_with_error(total, low)
    low, tail = _sum_with_error(low, tail)
    total, low = _sum_with_error(total, low)
    # Cancellation can leave the tail larger than the new low part.
    # Promote it before treating it as only a midpoint correction.
    if tail != wp.float64(0):
        low, tail = _sum_with_error(low, tail)
        total, low = _sum_with_error(total, low)
    return total, low, tail


@wp.func
def _rounded_sum(total: wp.float64, low: wp.float64, tail: wp.float64):
    """Round a three-part sum once, including either side of a tie."""
    total, low, tail = _fold_sum(total, low, tail)
    return _resolve_midpoint(total, low, tail)


@wp.func
def _charge_mean(
    total: wp.float64,
    low: wp.float64,
    tail: wp.float64,
    scale: wp.float64,
    unscaled: wp.float64,
    count: wp.float64,
):
    """Round the local charge numerator without overflowing either fold."""
    # Test in scaled units. Restoring the leading term alone can overflow
    # before an opposing low part brings the sum back into range.
    if wp.abs(total) >= _HALF_MAX * scale:
        low, tail = _sum_with_error(low, tail)
        total, low = _sum_with_error(
            total * wp.float64(0.5), low * wp.float64(0.5)
        )
        # Only the sign of the last residual can affect this large sum.
        # Restore it in the original units so a subnormal can break a tie.
        return _resolve_midpoint(total, low, tail / scale + unscaled) / (
            count * (scale * wp.float64(0.5))
        )
    if unscaled != wp.float64(0.0):
        # Fold before restoring the saved bits. A large tail can absorb
        # them even when combining it with low would leave an exact tie.
        total, low, tail = _fold_sum(total, low, tail)
        total, lost = _sum_with_error(total / scale, unscaled)
        low, lost = _sum_with_error(low / scale, lost)
        tail = tail / scale + lost
        scale = wp.float64(1.0)
    return _rounded_sum(total, low, tail) / (count * scale)


@wp.func
def _accumulate_local_charge(
    total: wp.float64,
    low: wp.float64,
    residual: wp.float64,
    count: wp.float64,
    charge: wp.float64,
):
    """Return three signed parts and a remainder, all in scaled units."""
    total, low, tail, error, _ = _add_weighted(total, low, count, charge)
    remainder = wp.float64(0)
    if low != wp.float64(0) and total == -low and wp.isfinite(total):
        # Opposite leading terms occupy two slots but contribute nothing.
        # Keep the three remaining terms without rounding any of them.
        return residual, tail, error, remainder
    residual, lost_tail = _sum_with_error(residual, tail)
    residual, lost_sum = _sum_with_error(residual, error)
    if lost_tail != wp.float64(0) or lost_sum != wp.float64(0):
        # The leading terms can overlap even when their sum is nonzero.
        # Free a slot only if they combine exactly without overflowing.
        if wp.isfinite(total + low):
            combined, correction = _sum_with_error(total, low)
            if correction == wp.float64(0):
                total = combined
                low = correction
        low, residual = _sum_with_error(low, residual)
        residual, lost_tail = _sum_with_error(residual, lost_tail)
        residual, lost_sum = _sum_with_error(residual, lost_sum)
        remainder = lost_tail + lost_sum
    return total, low, residual, remainder


@wp.func
def _accumulate_charge(
    total: wp.float64,
    low: wp.float64,
    residual: wp.float64,
    uncertainty: wp.float64,
    count: wp.float64,
    charge: wp.float64,
):
    """Accumulate the signed charge, retaining unresolved rounding errors."""
    total, low, tail, error, lost = _add_weighted(total, low, count, charge)
    # Multiplication by ±1 is exact even outside the safe product split
    # range. Keep all addition residuals and any other product uncertainty.
    if count == 1.0 or wp.abs(charge) == 1.0:
        lost = wp.float64(0)
    # Opposite donors can cancel even the bits lost from the low part.
    # Only unresolved errors beyond the third signed part are unsigned.
    residual, lost_tail = _sum_with_error(residual, tail)
    residual, lost_sum = _sum_with_error(residual, error)
    uncertainty += lost + wp.abs(lost_tail) + wp.abs(lost_sum)
    return total, low, residual, uncertainty


@wp.func
def _finish_charge(
    total: wp.float64,
    low: wp.float64,
    residual: wp.float64,
    uncertainty: wp.float64,
):
    """Fold signed parts together before testing for a zero net."""
    total, low = _sum_with_error(total, low)
    low, lost = _sum_with_error(low, residual)
    total, low = _sum_with_error(total, low)
    return total, low, uncertainty + wp.abs(lost)


@wp.func
def _scaled_mass_product(weight: wp.float64, mass: wp.float64):
    """Return a scaled product, its signed residual and a bound on lost bits."""
    zero = wp.float64(0.0)
    if weight == zero or mass == zero:
        return zero, zero, zero
    # Scale the larger factor so a tiny weight or mass survives.
    if wp.abs(weight) > mass:
        weight *= _MASS_SCALE
    else:
        mass *= _MASS_SCALE
    product = _fma(weight, mass, zero)
    error = _fma(weight, mass, -product)
    if wp.abs(product) < _FULL_PRODUCT and _lost_product_bits(
        weight, mass, product, error
    ):
        return product, error, _LEAST_SUBNORMAL
    return product, error, zero


@wp.func
def _compact_mass_parts(parts: _Partials, size: int):
    """Pack the expansion in place without dropping any signed bits."""
    # Nonoverlapping terms can still be fragments of the same significand.
    # Fold from largest to smallest, carrying each residual down and
    # storing the rounded high parts at the back of the same buffer.
    start = size
    carry = parts[size - 1]
    for offset in range(1, size):
        high, low = _sum_with_error(carry, parts[size - 1 - offset])
        carry = high
        if low != wp.float64(0.0):
            start -= 1
            parts[start] = high
            carry = low
    # Fold back up so the small parts fill gaps left by rounding above.
    used = int(0)
    for index in range(start, size):
        carry, low = _sum_with_error(carry, parts[index])
        if low != wp.float64(0.0):
            parts[used] = low
            used += 1
    if carry != wp.float64(0.0):
        parts[used] = carry
        used += 1
    return parts, used


@wp.func
def _last_mass_fits(
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    sorted_indices: wp.array2d(dtype=wp.int32),
    box: int,
    species: int,
    first: int,
    active: int,
    available: wp.float64,
    carry: wp.float64,
    tail: wp.float64,
    count: wp.float64,
):
    """Check a final survivor against the binary64 overflow midpoint."""
    # Subtract the midpoint inventory. These two nonoverlapping parts are
    # exact even for a subnormal count. Three rounded parts can lose the
    # sign after cancellation, so retain the full expansion in this check.
    parts = _Partials()
    parts[0] = count * _SCALED_HALF_STEP
    parts[1] = -count * _SCALED_LIMIT
    size = int(2)
    uncertainty = wp.float64(0.0)
    for donor in range(first, active):
        particle = sorted_indices[box, donor]
        mass = masses[box, particle, species]
        weight = concentration[box, particle]
        lanes = int(1)
        # The last sweep leaves carry and tail unchanged. Only the first
        # donor can be split. Its remaining weight is available-carry-tail.
        if donor == first:
            weight = available
            lanes = 3
        for lane in range(lanes):
            if lane == 1:
                weight = -carry
            elif lane == 2:
                weight = -tail
            product, error, lost = _scaled_mass_product(weight, mass)
            uncertainty += lost
            parts, size = _accumulate(parts, size, product)
            if size >= 0 and error != wp.float64(0.0):
                parts, size = _accumulate(parts, size, error)
            if size < 0:
                return False
            # Leave room for both parts of the next product.
            if size >= _MAX_PARTIALS - 1:
                parts, size = _compact_mass_parts(parts, size)
    parts, size = _accumulate(parts, size, uncertainty)
    # The largest partial determines the sign. Reject ties and exhaustion.
    if size <= 0:
        return False
    return parts[size - 1] < wp.float64(0.0)


@wp.kernel(module="unique")
def _plan_resampling(  # noqa: C901, PLR0915
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    counts: wp.array(dtype=wp.int32),
    retained_counts: wp.array(dtype=wp.int32),
    released_counts: wp.array(dtype=wp.int32),
    retained_indices: wp.array2d(dtype=wp.int32),
    released_indices: wp.array2d(dtype=wp.int32),
    sorted_indices: wp.array2d(dtype=wp.int32),
    replacement_masses: wp.array3d(dtype=wp.float64),
    replacement_concentration: wp.array2d(dtype=wp.float64),
    replacement_charge: wp.array2d(dtype=wp.float64),
    source_radii: wp.array2d(dtype=wp.float64),
    radius_error: wp.array(dtype=wp.float64),
    mean_error: wp.array(dtype=wp.float64),
    surface_error: wp.array(dtype=wp.float64),
    diversity_error: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
    invalid: wp.array(dtype=wp.int32),
    upstream_invalid: wp.array(dtype=wp.int32),
    radius_bound: wp.float64,
    mean_bound: wp.float64,
    surface_bound: wp.float64,
    diversity_bound: wp.float64,
    transport_counts: wp.array(dtype=wp.int32),
    transport_targets: wp.array2d(dtype=wp.int32),
    transport_donors: wp.array2d(dtype=wp.int32),
    transport_overlaps: wp.array2d(dtype=wp.float64),
) -> None:
    """Plan one box sequentially; output rows remain caller-owned storage."""
    box = cast(int, wp.tid())
    if transport_counts:
        transport_counts[box] = 0
    if invalid[0] != 0 or upstream_invalid[0] != 0 or counts[box] == 0:
        return
    n_particles = concentration.shape[1]
    n_species = density.shape[0]
    active = int(0)
    for particle in range(n_particles):
        retained_indices[box, particle] = -1
        released_indices[box, particle] = -1
        sorted_indices[box, particle] = -1
        source_radii[box, particle] = wp.float64(0.0)
        replacement_concentration[box, particle] = wp.float64(0.0)
        replacement_charge[box, particle] = wp.float64(0.0)
        for species in range(n_species):
            replacement_masses[box, particle, species] = wp.float64(0.0)
        if concentration[box, particle] > 0.0:
            _lane_write(
                sorted_indices,
                released_indices,
                box,
                active,
                n_particles,
                particle,
            )
            source_radii[box, particle] = _radius(
                masses, density, box, particle, n_species
            )
            active += 1
    kept = active - counts[box]
    retained_counts[box] = kept
    released_counts[box] = counts[box]
    # Bitonic compare-exchange network.  Inactive lanes are greater-than-all
    # sentinels, so active sources finish in ascending CPU P2 key order.
    padded = int(1)
    while padded < n_particles:
        padded *= 2
    span = int(2)
    while span <= padded:
        stride = span // 2
        while stride > 0:
            for position in range(padded):
                partner = position ^ stride
                if partner > position and partner < padded:
                    ascending = (position & span) == 0
                    left = _lane_read(
                        sorted_indices,
                        released_indices,
                        box,
                        position,
                        n_particles,
                    )
                    right = _lane_read(
                        sorted_indices,
                        released_indices,
                        box,
                        partner,
                        n_particles,
                    )
                    swap = _less_source(
                        masses,
                        charge,
                        source_radii,
                        box,
                        right if ascending else left,
                        left if ascending else right,
                        n_species,
                    )
                    if swap:
                        _lane_write(
                            sorted_indices,
                            released_indices,
                            box,
                            position,
                            n_particles,
                            right,
                        )
                        _lane_write(
                            sorted_indices,
                            released_indices,
                            box,
                            partner,
                            n_particles,
                            left,
                        )
            stride //= 2
        span *= 2
    for particle in range(n_particles):
        sorted_indices[box, particle] = _lane_read(
            sorted_indices,
            released_indices,
            box,
            particle,
            n_particles,
        )
    source_number = wp.float64(0.0)
    source_number_error = wp.float64(0.0)
    source_number_tail = wp.float64(0.0)
    for source in range(active):
        source_number, roundoff = _sum_with_error(
            source_number,
            concentration[box, sorted_indices[box, source]],
        )
        source_number_error, lost = _sum_with_error(
            source_number_error, roundoff
        )
        source_number_tail += lost
    source_number = _rounded_sum(
        source_number, source_number_error, source_number_tail
    )
    equal = source_number / wp.float64(kept)
    mass_threshold = _HALF_MAX / wp.float64(kept)
    near_ceiling = bool(False)
    source = int(0)
    # Match the CPU local-count sweep, including every trailing donor even
    # when its count is smaller than one ULP of the cumulative population.
    available = concentration[box, sorted_indices[box, 0]]
    # Keep the residual of target need minus donor availability across
    # both kinds of boundary, even when the rounded counts tie.
    carry = wp.float64(0.0)
    tail = wp.float64(0.0)
    for target in range(kept):
        needed = equal
        last = target == kept - 1
        first = bool(True)
        first_source = source
        first_available = available
        charge_sum = wp.float64(0.0)
        charge_error = wp.float64(0.0)
        charge_tail = wp.float64(0.0)
        charge_scale = wp.float64(1.0)
        unscaled_charge = wp.float64(0.0)
        while source < active and (last or needed > wp.float64(0)):
            overlap = available if last else wp.min(needed, available)
            source_particle = sorted_indices[box, source]
            low = carry
            residual = tail
            if not last:
                difference, error = _sum_with_error(needed, -available)
                carry, lost = _sum_with_error(carry, error)
                needed, carry = _sum_with_error(difference, carry)
                # Match the native third part when the correction rounds.
                tail += lost
                if tail != wp.float64(0.0):
                    carry, tail = _sum_with_error(carry, tail)
                    needed, carry = _sum_with_error(needed, carry)
            split_donor = not last and needed < wp.float64(0.0)
            # Retain corrections only for the interval that ends. The
            # first entry can carry a donor residual, later ones a target's.
            if first and not split_donor:
                low = -low
                residual = -residual
            elif first or not split_donor:
                low = wp.float64(0.0)
                residual = wp.float64(0.0)
            for lane in range(3):
                part = overlap
                if lane == 1:
                    part = low
                elif lane == 2:
                    part = residual
                if part != wp.float64(0.0):
                    # A positive release leaves row kept unused. Borrow it
                    # for one correction per species until this target ends.
                    for species in range(n_species):
                        mass_sum, mass_error = _accumulate_inventory(
                            replacement_masses[box, target, species],
                            replacement_masses[box, kept, species],
                            part * masses[box, source_particle, species],
                        )
                        replacement_masses[box, target, species] = mass_sum
                        replacement_masses[box, kept, species] = mass_error
                    if transport_counts:
                        entry = transport_counts[box]
                        transport_targets[box, entry] = target
                        transport_donors[box, entry] = source_particle
                        transport_overlaps[box, entry] = part
                        transport_counts[box] = entry + 1
                    q = charge[box, source_particle]
                    if q != 0.0:
                        # A partial sum can overflow before opposite donors
                        # cancel. Halve the numerator and denominator together
                        # only when necessary, keeping all signed corrections.
                        product = part * q
                        if not wp.isfinite(charge_sum + product * charge_scale):
                            # A power-of-two shift is exact except at the
                            # subnormal limit. Keep lost bits in the original
                            # units so they survive later cancellation.
                            half_error = charge_error * wp.float64(0.5)
                            half_tail = charge_tail * wp.float64(0.5)
                            unscaled_charge += (
                                charge_error - (half_error + half_error)
                            ) / charge_scale
                            unscaled_charge += (
                                charge_tail - (half_tail + half_tail)
                            ) / charge_scale
                            charge_scale *= wp.float64(0.5)
                            charge_sum *= wp.float64(0.5)
                            charge_error = half_error
                            charge_tail = half_tail
                        # Scale the larger factor. A subnormal overlap or
                        # charge can round to zero before multiplication.
                        charge_part = part
                        if wp.abs(part) > wp.abs(q):
                            charge_part *= charge_scale
                        else:
                            q *= charge_scale
                        if charge_scale != wp.float64(1.0):
                            # A new product may also lose a subnormal bit,
                            # including after the large terms have cancelled.
                            unscaled_charge += (
                                product - charge_part * q / charge_scale
                            )
                        (
                            charge_sum,
                            charge_error,
                            charge_tail,
                            remainder,
                        ) = _accumulate_local_charge(
                            charge_sum,
                            charge_error,
                            charge_tail,
                            charge_part,
                            q,
                        )
                        # Keep any remaining signed bits with the bits lost
                        # to scaling, in the original charge units.
                        unscaled_charge += remainder / charge_scale
            first = False
            if split_donor:
                available = -needed
            else:
                source += 1
                if source < active:
                    available = concentration[box, sorted_indices[box, source]]
        for species in range(n_species):
            inventory = (
                replacement_masses[box, target, species]
                + replacement_masses[box, kept, species]
            )
            mean_mass = inventory / equal
            # Only the last target takes excess weight. As on CPU, check
            # the upper exponent range even if the division stayed finite.
            if (
                mean_mass >= _HALF_MAX
                and wp.isfinite(inventory)
                and equal > wp.float64(0.0)
            ):
                if last and not _last_mass_fits(
                    masses,
                    concentration,
                    sorted_indices,
                    box,
                    species,
                    first_source,
                    active,
                    first_available,
                    carry,
                    tail,
                    equal,
                ):
                    # Use the existing nonfinite rejection path after
                    # clearing the correction row for every species.
                    mean_mass = wp.float64(wp.inf)
                else:
                    mean_mass = wp.min(mean_mass, _MAX_MASS)
            if mean_mass * equal >= mass_threshold:
                near_ceiling = True
            replacement_masses[box, target, species] = mean_mass
            replacement_masses[box, kept, species] = wp.float64(0.0)
        replacement_charge[box, target] = _charge_mean(
            charge_sum,
            charge_error,
            charge_tail,
            charge_scale,
            unscaled_charge,
            equal,
        )
        replacement_concentration[box, target] = equal
    if near_ceiling:
        _fit_survivor_mass_range(
            replacement_masses, box, kept, equal, mass_threshold
        )
    current = int(0)
    for particle in range(n_particles):
        if concentration[box, particle] > 0.0:
            if current < kept:
                retained_indices[box, current] = particle
            else:
                released_indices[box, current - kept] = particle
            current += 1
    for particle in range(current, n_particles):
        released_indices[box, particle] = -1
    source_net = wp.float64(0)
    source_low = wp.float64(0)
    source_tail = wp.float64(0)
    source_uncertainty = wp.float64(0)
    target_net = wp.float64(0)
    target_low = wp.float64(0)
    target_tail = wp.float64(0)
    target_uncertainty = wp.float64(0)
    neutral_margin = wp.float64(0)
    replacement_number = wp.float64(0.0)
    number_error = wp.float64(0.0)
    source_moment = wp.float64(0.0)
    source_mean = wp.float64(0.0)
    source_surface = wp.float64(0.0)
    replacement_moment = wp.float64(0.0)
    replacement_mean = wp.float64(0.0)
    replacement_surface = wp.float64(0.0)
    replacement_values_finite = bool(True)
    source_species_count = int(0)
    source_diversity = _riemer_diversity_scattered(
        masses, concentration, sorted_indices, box, active, n_species
    )
    for item in range(active):
        particle = sorted_indices[box, item]
        weight = concentration[box, particle]
        q = charge[box, particle]
        # Scale before adding so a finite allowance survives gross overflow.
        neutral_margin += _CHARGE_ROUNDOFF * wp.abs(weight * q)
        source_net, source_low, source_tail, source_uncertainty = (
            _accumulate_charge(
                source_net,
                source_low,
                source_tail,
                source_uncertainty,
                weight,
                q,
            )
        )
        radius = source_radii[box, particle]
        source_moment += concentration[box, particle] * radius * radius * radius
        source_mean += concentration[box, particle] * radius
        source_surface += (
            concentration[box, particle]
            * wp.float64(4.0)
            * _PI
            * radius
            * radius
        )
    for item in range(kept):
        if not wp.isfinite(
            replacement_concentration[box, item]
        ) or not wp.isfinite(replacement_charge[box, item]):
            replacement_values_finite = False
        count = replacement_concentration[box, item]
        replacement_number, number_error = _accumulate_inventory(
            replacement_number,
            number_error,
            count,
        )
        target_net, target_low, target_tail, target_uncertainty = (
            _accumulate_charge(
                target_net,
                target_low,
                target_tail,
                target_uncertainty,
                count,
                replacement_charge[box, item],
            )
        )
        volume = wp.float64(0.0)
        for species in range(n_species):
            if not wp.isfinite(replacement_masses[box, item, species]):
                replacement_values_finite = False
            volume += replacement_masses[box, item, species] / density[species]
        # Reject empty survivors before staging fields, including when
        # all count-mass products underflow despite positive overlaps.
        nonfinite = not wp.isfinite(equal) or not wp.isfinite(volume)
        if nonfinite or volume <= 0.0:
            if transport_counts:
                transport_counts[box] = 0
            status[box] = PLANNING_EXACT_INVENTORY_FAILURE
            if nonfinite:
                status[box] = PLANNING_NONFINITE_FAILURE
            return
        radius = wp.pow(
            wp.float64(3.0) * volume / (wp.float64(4.0) * _PI),
            wp.float64(1.0) / wp.float64(3.0),
        )
        replacement_moment += equal * radius * radius * radius
        replacement_mean += equal * radius
        replacement_surface += equal * wp.float64(4.0) * _PI * radius * radius
    replacement_number += number_error
    source_net, source_low, source_uncertainty = _finish_charge(
        source_net, source_low, source_tail, source_uncertainty
    )
    target_net, target_low, target_uncertainty = _finish_charge(
        target_net, target_low, target_tail, target_uncertainty
    )
    replacement_diversity = _riemer_diversity_dense(
        replacement_masses,
        replacement_concentration,
        box,
        kept,
        n_species,
    )
    radius_error[box] = wp.float64(0.0)
    mean_error[box] = wp.float64(0.0)
    surface_error[box] = wp.float64(0.0)
    if source_moment == 0.0:
        if replacement_moment != 0.0:
            radius_error[box] = wp.float64(wp.inf)
    else:
        radius_error[box] = wp.abs(replacement_moment - source_moment) / wp.abs(
            source_moment
        )
    if source_mean == 0.0:
        if replacement_mean != 0.0:
            mean_error[box] = wp.float64(wp.inf)
    else:
        mean_error[box] = wp.abs(replacement_mean - source_mean) / wp.abs(
            source_mean
        )
    if source_surface == 0.0:
        if replacement_surface != 0.0:
            surface_error[box] = wp.float64(wp.inf)
    else:
        surface_error[box] = wp.abs(
            replacement_surface - source_surface
        ) / wp.abs(source_surface)
    diversity_error[box] = wp.abs(replacement_diversity - source_diversity)
    status[box] = PLANNING_SUCCESS
    # The interval sweep preserves number, species inventory, and charge.  The
    # explicit check makes finite precision drift a planning (not commit) error.
    if status[box] == PLANNING_SUCCESS and wp.abs(
        replacement_number - source_number
    ) > (wp.float64(1e-12) * wp.abs(source_number) + wp.float64(1e-30)):
        status[box] = PLANNING_EXACT_INVENTORY_FAILURE
    # Use the neutral allowance only for a proven zero. A rounded product
    # or an unresolved low part can otherwise conceal a real signed net.
    charge_limit = _CHARGE_RTOL * wp.abs(source_net)
    if source_net == 0 and source_low == 0 and source_uncertainty == 0:
        charge_limit = neutral_margin
    delta, lost = _sum_with_error(target_net, -source_net)
    correction, lost_low = _sum_with_error(target_low, -source_low)
    charge_delta, lost_delta = _sum_with_error(delta, correction)
    uncertainty = source_uncertainty + target_uncertainty
    uncertainty += wp.abs(lost) + wp.abs(lost_low) + wp.abs(lost_delta)
    if status[box] == PLANNING_SUCCESS and (
        wp.abs(charge_delta) + uncertainty > charge_limit + _CHARGE_ATOL
    ):
        status[box] = PLANNING_EXACT_INVENTORY_FAILURE
    for species in range(n_species):
        source_mass = wp.float64(0.0)
        source_mass_error = wp.float64(0.0)
        replacement_mass = wp.float64(0.0)
        replacement_mass_error = wp.float64(0.0)
        for item in range(active):
            particle = sorted_indices[box, item]
            source_mass, source_mass_error = _accumulate_inventory(
                source_mass,
                source_mass_error,
                concentration[box, particle] * masses[box, particle, species],
            )
        for item in range(kept):
            replacement_mass, replacement_mass_error = _accumulate_inventory(
                replacement_mass,
                replacement_mass_error,
                replacement_concentration[box, item]
                * replacement_masses[box, item, species],
            )
        source_mass += source_mass_error
        replacement_mass += replacement_mass_error
        if source_mass > 0.0:
            source_species_count += 1
        if not wp.isfinite(source_mass) or not wp.isfinite(replacement_mass):
            replacement_values_finite = False
        elif status[box] == PLANNING_SUCCESS and wp.abs(
            replacement_mass - source_mass
        ) > (wp.float64(1e-12) * wp.abs(source_mass) + wp.float64(1e-30)):
            status[box] = PLANNING_EXACT_INVENTORY_FAILURE
    if status[box] == PLANNING_SUCCESS and (
        not replacement_values_finite
        or not wp.isfinite(equal)
        or not wp.isfinite(source_number)
        or not wp.isfinite(source_net)
        or not wp.isfinite(neutral_margin)
        or not wp.isfinite(charge_delta)
        or not wp.isfinite(uncertainty)
        or not wp.isfinite(replacement_number)
        or not wp.isfinite(target_net)
        or not wp.isfinite(source_moment)
        or not wp.isfinite(source_mean)
        or not wp.isfinite(source_surface)
        or not wp.isfinite(replacement_moment)
        or not wp.isfinite(replacement_mean)
        or not wp.isfinite(replacement_surface)
        or not wp.isfinite(source_diversity)
        or not wp.isfinite(replacement_diversity)
        or not wp.isfinite(radius_error[box])
        or not wp.isfinite(mean_error[box])
        or not wp.isfinite(surface_error[box])
        or not wp.isfinite(diversity_error[box])
    ):
        status[box] = PLANNING_NONFINITE_FAILURE
    elif status[box] == PLANNING_SUCCESS and (
        radius_error[box] > radius_bound or not wp.isfinite(radius_error[box])
    ):
        status[box] = PLANNING_RADIUS_CUBED_FAILURE
    elif mean_error[box] > mean_bound or not wp.isfinite(mean_error[box]):
        status[box] = PLANNING_MEAN_RADIUS_FAILURE
    elif surface_error[box] > surface_bound or not wp.isfinite(
        surface_error[box]
    ):
        status[box] = PLANNING_SURFACE_FAILURE
    elif source_species_count > 1 and diversity_error[box] > diversity_bound:
        status[box] = PLANNING_DIVERSITY_FAILURE


# The product residuals require separately rounded operations in this planner.
_plan_resampling.module.options["fuse_fp"] = False


@wp.kernel
def _commit_resampling(
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    counts: wp.array(dtype=wp.int32),
    retained_counts: wp.array(dtype=wp.int32),
    retained_indices: wp.array2d(dtype=wp.int32),
    released_indices: wp.array2d(dtype=wp.int32),
    replacement_masses: wp.array3d(dtype=wp.float64),
    replacement_concentration: wp.array2d(dtype=wp.float64),
    replacement_charge: wp.array2d(dtype=wp.float64),
    invalid: wp.array(dtype=wp.int32),
    planning_failed: wp.array(dtype=wp.int32),
    upstream_invalid: wp.array(dtype=wp.int32),
) -> None:
    """Commit all successful box plans in one fixed-shape launch."""
    box, particle, species = wp.tid()
    if (
        invalid[0] != 0
        or planning_failed[0] != 0
        or upstream_invalid[0] != 0
        or counts[box] == 0
    ):
        return
    if particle < retained_counts[box]:
        target = retained_indices[box, particle]
        masses[box, target, species] = replacement_masses[
            box, particle, species
        ]
        if species == 0:
            concentration[box, target] = replacement_concentration[
                box, particle
            ]
            charge[box, target] = replacement_charge[box, particle]
    if particle < counts[box]:
        target = released_indices[box, particle]
        masses[box, target, species] = wp.float64(0.0)
        if species == 0:
            concentration[box, target] = wp.float64(0.0)
            charge[box, target] = wp.float64(0.0)


@wp.kernel
def _aggregate_planning_status(
    counts: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    result: wp.array(dtype=wp.int32),
    invalid: wp.array(dtype=wp.int32),
    upstream_invalid: wp.array(dtype=wp.int32),
) -> None:
    """Record whether any nonzero-demand box failed planning."""
    box = wp.tid()
    if (
        invalid[0] == 0
        and upstream_invalid[0] == 0
        and counts[box] != 0
        and status[box] != PLANNING_SUCCESS
    ):
        wp.atomic_add(result, 0, 1)


@wp.kernel
def _scan_representative_volume_scaling(  # noqa: C901
    masses: wp.array3d(dtype=wp.float64),
    concentration: wp.array2d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    density: wp.array(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    demand: wp.array(dtype=wp.float64),
    scaling_required: wp.array(dtype=wp.int32),
    requested_scale: wp.array(dtype=wp.float64),
    minimum_scale: wp.array(dtype=wp.float64),
    minimum_volume: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
) -> None:
    """Check physical and volume scaling sidecars in one read-only scan."""
    box, particle, species = wp.tid()
    if not wp.isfinite(masses[box, particle, species]) or (
        masses[box, particle, species] < 0.0
    ):
        wp.atomic_add(status, 0, 1)
    if concentration[box, particle] == 0.0 and (
        masses[box, particle, species] != 0.0
    ):
        wp.atomic_add(status, 0, 1)
    if species == 0:
        if not wp.isfinite(concentration[box, particle]) or (
            concentration[box, particle] < 0.0
        ):
            wp.atomic_add(status, 0, 1)
        if not wp.isfinite(charge[box, particle]):
            wp.atomic_add(status, 0, 1)
        if concentration[box, particle] == 0.0 and charge[box, particle] != 0.0:
            wp.atomic_add(status, 0, 1)
        if concentration[box, particle] > 0.0:
            total_mass = wp.float64(0.0)
            for mass_species in range(density.shape[0]):
                total_mass += masses[box, particle, mass_species]
            if not wp.isfinite(total_mass) or total_mass <= 0.0:
                wp.atomic_add(status, 0, 1)
        if scaling_required[box] == 1 and demand[box] > 0.0:
            scaled_concentration = (
                concentration[box, particle] * requested_scale[box]
            )
            if concentration[box, particle] > 0.0 and (
                not wp.isfinite(scaled_concentration)
                or scaled_concentration <= 0.0
            ):
                wp.atomic_add(status, 0, 1)
    if particle == 0 and species == 0:
        if not wp.isfinite(volume[box]) or volume[box] <= 0.0:
            wp.atomic_add(status, 0, 1)
        if not wp.isfinite(demand[box]) or demand[box] < 0.0:
            wp.atomic_add(status, 0, 1)
        if scaling_required[box] != 0 and scaling_required[box] != 1:
            wp.atomic_add(status, 0, 1)
        if (
            not wp.isfinite(requested_scale[box])
            or not wp.isfinite(minimum_scale[box])
            or not wp.isfinite(minimum_volume[box])
            or minimum_scale[box] <= 0.0
            or requested_scale[box] < minimum_scale[box]
            or requested_scale[box] > 1.0
            or minimum_volume[box] <= 0.0
        ):
            wp.atomic_add(status, 0, 1)
        if scaling_required[box] == 1 and demand[box] > 0.0:
            wp.atomic_add(status, 1, 1)
            if volume[box] * requested_scale[box] < minimum_volume[box]:
                wp.atomic_add(status, 0, 1)


@wp.kernel
def _scan_density_p4(
    density: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
) -> None:
    """Validate global density state, including empty particle-box inputs."""
    density_index = wp.tid()
    if not wp.isfinite(density[density_index]) or density[density_index] <= 0.0:
        wp.atomic_add(status, 0, 1)


@wp.kernel
def _resolve_representative_volume_selection(
    demand: wp.array(dtype=wp.float64),
    scaling_required: wp.array(dtype=wp.int32),
    selected: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
    upstream_invalid: wp.array(dtype=wp.int32),
) -> None:
    """Capture the immutable selected-row predicate before any writes."""
    box = wp.tid()
    if (
        status[0] == 0
        and upstream_invalid[0] == 0
        and scaling_required[box] == 1
        and demand[box] > 0.0
    ):
        selected[box] = 1
    else:
        selected[box] = 0


@wp.kernel
def _write_resolved_representative_scale(
    selected: wp.array(dtype=wp.int32),
    requested_scale: wp.array(dtype=wp.float64),
    resolved_scale: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
    upstream_invalid: wp.array(dtype=wp.int32),
) -> None:
    """Write the volume scaling diagnostic after read-only preflight."""
    box = wp.tid()
    if status[0] != 0 or upstream_invalid[0] != 0:
        return
    if selected[box] == 1:
        resolved_scale[box] = requested_scale[box]
    else:
        resolved_scale[box] = wp.float64(1.0)


@wp.kernel
def _apply_representative_volume_scaling(
    concentration: wp.array2d(dtype=wp.float64),
    volume: wp.array(dtype=wp.float64),
    demand: wp.array(dtype=wp.float64),
    selected: wp.array(dtype=wp.int32),
    requested_scale: wp.array(dtype=wp.float64),
    status: wp.array(dtype=wp.int32),
    upstream_invalid: wp.array(dtype=wp.int32),
) -> None:
    """Scale only selected volume, concentration, and demand storage."""
    box, particle = wp.tid()
    if status[0] == 0 and upstream_invalid[0] == 0 and selected[box] == 1:
        factor = requested_scale[box]
        concentration[box, particle] *= factor
        if particle == 0:
            volume[box] *= factor
            demand[box] *= factor


@wp.kernel
def _reset_prepared_status(
    first: wp.array(dtype=wp.int32),
    second: wp.array(dtype=wp.int32),
) -> None:
    """Reset two preparation-owned scalar status arrays on device."""
    first[0] = 0
    second[0] = 0


@wp.kernel
def _reset_prepared_scaling_status(
    status: wp.array(dtype=wp.int32),
) -> None:
    """Reset the invalid and selected scaling status lanes on device."""
    status[0] = 0
    status[1] = 0


def _require_exact_bound(name: str, value: Any) -> float:
    """Return a finite nonnegative exact Python-float diagnostic bound."""
    if type(value) is not float:
        raise TypeError(f"{name} must be an exact Python float")
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _field(container: Any, name: str) -> Any:
    """Return a required particle field with a stable validation error."""
    try:
        return getattr(container, name)
    except AttributeError as exc:
        raise ValueError(f"particles must provide {name}") from exc


def _validate_array(
    value: Any,
    name: str,
    rank: int,
    shape: tuple[int, ...],
    dtype: Any,
    device: Any,
) -> None:
    """Validate caller-owned Warp metadata without reading array values."""
    if not _is_warp_array_like(value):
        raise TypeError(f"{name} must be a Warp array")
    if value.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}")
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if value.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if str(value.device) != str(device):
        raise ValueError(f"{name} must be on the particle device")
    _require_contiguous_array(value, name)


def _require_contiguous_array(value: Any, name: str) -> None:
    """Reject strided Warp views before pointer-range ownership checks."""
    strides = getattr(value, "strides", None)
    if strides is None:
        return
    dtype_sizes = {wp.float64: 8, wp.int32: 4}
    expected_strides: list[int] = []
    stride = dtype_sizes[value.dtype]
    for dimension in reversed(value.shape):
        expected_strides.insert(0, stride)
        stride *= dimension
    if tuple(strides) != tuple(expected_strides):
        raise ValueError(f"{name} must be a contiguous, non-view Warp array")


def _ranges_overlap(left: Any, right: Any) -> bool:
    """Return whether two caller allocations have overlapping byte ranges."""
    if int(np.prod(left.shape)) == 0 or int(np.prod(right.shape)) == 0:
        return False
    dtype_sizes = {wp.float64: 8, wp.int32: 4}
    left_itemsize = dtype_sizes[left.dtype]
    right_itemsize = dtype_sizes[right.dtype]
    left_start = int(left.ptr)
    right_start = int(right.ptr)
    left_end = left_start + int(np.prod(left.shape)) * left_itemsize
    right_end = right_start + int(np.prod(right.shape)) * right_itemsize
    return left_start < right_end and right_start < left_end


def _validate_buffers(
    buffers: ResamplingBuffers,
    b: int,
    n: int,
    s: int,
    device: Any,
    protected: list[Any],
) -> None:
    """Validate buffer metadata and enforce distinct non-aliasing storage."""
    if not isinstance(buffers, ResamplingBuffers):
        raise TypeError("buffers must be a ResamplingBuffers")
    schema = (
        ("retained_counts", 1, (b,), wp.int32),
        ("released_counts", 1, (b,), wp.int32),
        ("retained_indices", 2, (b, n), wp.int32),
        ("released_indices", 2, (b, n), wp.int32),
        ("sorted_indices", 2, (b, n), wp.int32),
        ("replacement_masses", 3, (b, n, s), wp.float64),
        ("replacement_concentration", 2, (b, n), wp.float64),
        ("replacement_charge", 2, (b, n), wp.float64),
        ("source_radii", 2, (b, n), wp.float64),
        ("radius_cubed_relative_error", 1, (b,), wp.float64),
        ("mean_radius_relative_error", 1, (b,), wp.float64),
        ("surface_relative_error", 1, (b,), wp.float64),
        ("diversity_absolute_error", 1, (b,), wp.float64),
        ("planning_status", 1, (b,), wp.int32),
    )
    values = []
    for name, rank, shape, dtype in schema:
        value = getattr(buffers, name)
        _validate_array(value, name, rank, shape, dtype, device)
        values.append(value)
    all_arrays = protected + values
    for index, left in enumerate(all_arrays):
        for right in all_arrays[index + 1 :]:
            if _ranges_overlap(left, right):
                raise ValueError("resampling arrays must not overlap")


@dataclass(frozen=True)
class _PreparedResamplingCall:
    """Pin one allocation-complete resampling launch sequence.

    Setup freezes metadata, arrays, controls, and workspace allocation by
    identity. Enqueue uses these retained references for device-side validation,
    planning, and commit only; it performs no host readback, allocation,
    transfer, synchronization, lookup, rebinding, or recovery. This private
    record is concrete-module-only. Rejection before commit is pre-writer;
    rollback is not promised after a commit writer launches.
    """

    result: Any
    masses: Any
    concentration: Any
    charge: Any
    density: Any
    volume: Any
    required_release_counts: Any
    buffer_arrays: tuple[Any, ...]
    bounds: tuple[float, float, float, float]
    dimensions: tuple[int, int, int]
    device: Any
    invalid: Any
    planning_failed: Any
    upstream_invalid: Any
    transport: tuple[Any, ...] | None = None
    field_plans: tuple[tuple[Any, tuple[int, ...], tuple[Any, ...]], ...] = ()
    field_commits: tuple[tuple[Any, tuple[int, ...], tuple[Any, ...]], ...] = ()


@dataclass(frozen=True)
class _PreparedRepresentativeVolumeScalingCall:
    """Pin one allocation-complete representative-scaling sequence.

    Setup freezes metadata, arrays, controls, and workspace allocation by
    identity. Enqueue uses these retained references for device-side validation,
    selection, and scaling only; it performs no host readback, allocation,
    transfer, synchronization, lookup, rebinding, or recovery. This private
    record is concrete-module-only. Rejection before scaling is pre-writer;
    rollback is not promised after a scaling writer launches.
    """

    result: tuple[Any, Any, Any]
    masses: Any
    concentration: Any
    charge: Any
    density: Any
    volume: Any
    provisional_source_demand: Any
    scaling_required: Any
    requested_scale: Any
    minimum_scale: Any
    minimum_volume: Any
    resolved_scale: Any
    dimensions: tuple[int, int, int]
    device: Any
    status: Any
    selected: Any
    upstream_invalid: Any


def _validate_prepared_upstream(
    upstream_invalid: Any | None,
    device: Any,
) -> Any:
    """Return a same-device scalar gate, allocating the standalone gate."""
    if upstream_invalid is None:
        return wp.zeros(1, dtype=wp.int32, device=device)
    _validate_array(
        upstream_invalid,
        "upstream_invalid",
        1,
        (1,),
        wp.int32,
        device,
    )
    return upstream_invalid


def _enqueue_resampling_validation(
    prepared: _PreparedResamplingCall,
) -> None:
    """Reset and enqueue the complete read-only resampling validation."""
    b, n, s = prepared.dimensions
    wp.launch(
        _reset_prepared_status,
        dim=1,
        inputs=[prepared.invalid, prepared.planning_failed],
        device=prepared.device,
    )
    if b:
        wp.launch(
            _scan_population,
            dim=b,
            inputs=[
                prepared.masses,
                prepared.concentration,
                prepared.charge,
                prepared.density,
                prepared.volume,
                3,
                prepared.invalid,
            ],
            device=prepared.device,
        )
    if b:
        wp.launch(
            _scan_particle_values,
            dim=(b, n, s),
            inputs=[
                prepared.masses,
                prepared.concentration,
                prepared.charge,
                prepared.density,
                prepared.volume,
                prepared.invalid,
            ],
            device=prepared.device,
        )
        wp.launch(
            _scan_slot_state,
            dim=(b, n),
            inputs=[
                prepared.masses,
                prepared.concentration,
                prepared.density,
                prepared.invalid,
            ],
            device=prepared.device,
        )
        wp.launch(
            _validate_counts,
            dim=b,
            inputs=[
                prepared.concentration,
                prepared.required_release_counts,
                prepared.invalid,
            ],
            device=prepared.device,
        )
    wp.launch(
        _scan_density,
        dim=s,
        inputs=[prepared.density, prepared.invalid],
        device=prepared.device,
    )


def _prepare_resampling_step_gpu(
    particles: Any,
    required_release_counts: Any,
    buffers: ResamplingBuffers,
    *,
    radius_cubed_relative_error: float = 1.0,
    mean_radius_relative_error: float = 1.0,
    surface_relative_error: float = 1.0,
    diversity_absolute_error: float = 1.0,
    _upstream_invalid: Any | None = None,
) -> _PreparedResamplingCall:
    """Validate metadata, allocate, and pin one private resampling invocation.

    This private setup phase validates fixed schemas and controls but does not
    inspect mutable payload values. Enqueue owns device validation and all
    writes; observation is the sole status readback.
    """
    kind = particle_distribution_code(particles)
    if kind != 3:
        raise ValueError("native exhaustion supports only particle_resolved")
    bounds = (
        _require_exact_bound(
            "radius_cubed_relative_error", radius_cubed_relative_error
        ),
        _require_exact_bound(
            "mean_radius_relative_error", mean_radius_relative_error
        ),
        _require_exact_bound("surface_relative_error", surface_relative_error),
        _require_exact_bound(
            "diversity_absolute_error", diversity_absolute_error
        ),
    )
    masses = _field(particles, "masses")
    if not _is_warp_array_like(masses):
        raise TypeError("masses must be a Warp array")
    if masses.ndim != 3:
        raise ValueError("masses must have rank 3")
    if masses.dtype != wp.float64:
        raise ValueError("masses must have dtype float64")
    _require_contiguous_array(masses, "masses")
    b, n, s = tuple(masses.shape)
    if n == 0:
        raise ValueError("particle capacity must be positive")
    if s == 0:
        raise ValueError("species capacity must be positive")
    device = masses.device
    concentration = _field(particles, "population")
    charge = _field(particles, "charge")
    density = _field(particles, "density")
    volume = _field(particles, "volume")
    _validate_array(
        concentration, "concentration", 2, (b, n), wp.float64, device
    )
    _validate_array(charge, "charge", 2, (b, n), wp.float64, device)
    _validate_array(density, "density", 1, (s,), wp.float64, device)
    _validate_array(volume, "volume", 1, (b,), wp.float64, device)
    _validate_array(
        required_release_counts,
        "required_release_counts",
        1,
        (b,),
        wp.int32,
        device,
    )
    _validate_buffers(
        buffers,
        b,
        n,
        s,
        device,
        [
            masses,
            concentration,
            charge,
            density,
            volume,
            required_release_counts,
        ],
    )
    buffer_arrays = tuple(
        getattr(buffers, name)
        for name in (
            "retained_counts",
            "released_counts",
            "retained_indices",
            "released_indices",
            "sorted_indices",
            "replacement_masses",
            "replacement_concentration",
            "replacement_charge",
            "source_radii",
            "radius_cubed_relative_error",
            "mean_radius_relative_error",
            "surface_relative_error",
            "diversity_absolute_error",
            "planning_status",
        )
    )
    prepared = _PreparedResamplingCall(
        result=particles,
        masses=masses,
        concentration=concentration,
        charge=charge,
        density=density,
        volume=volume,
        required_release_counts=required_release_counts,
        buffer_arrays=buffer_arrays,
        bounds=bounds,
        dimensions=(b, n, s),
        device=device,
        invalid=wp.zeros(1, dtype=wp.int32, device=device),
        planning_failed=wp.zeros(1, dtype=wp.int32, device=device),
        upstream_invalid=_validate_prepared_upstream(_upstream_invalid, device),
    )
    return prepared


def _enqueue_prepared_resampling_call(
    prepared: _PreparedResamplingCall,
) -> Any:
    """Enqueue one fixed resampling sequence using only pinned arrays.

    This phase performs no allocation, host readback, synchronization, or
    container lookup. A writer launch has the primitive's no-rollback boundary.
    """
    _enqueue_resampling_validation(prepared)
    b, n, s = prepared.dimensions
    if not b:
        return prepared.result
    buffers = prepared.buffer_arrays
    wp.launch(
        _plan_resampling,
        dim=b,
        inputs=[
            prepared.masses,
            prepared.concentration,
            prepared.charge,
            prepared.density,
            prepared.required_release_counts,
            *buffers,
            prepared.invalid,
            prepared.upstream_invalid,
            *prepared.bounds,
            *(prepared.transport or (None, None, None, None)),
        ],
        device=prepared.device,
    )
    wp.launch(
        _aggregate_planning_status,
        dim=b,
        inputs=[
            prepared.required_release_counts,
            buffers[13],
            prepared.planning_failed,
            prepared.invalid,
            prepared.upstream_invalid,
        ],
        device=prepared.device,
    )
    # Include additive fields in the same all-box decision as particles.
    for kernel, dim, inputs in prepared.field_plans:
        wp.launch(kernel, dim=dim, inputs=inputs, device=prepared.device)
    wp.launch(
        _commit_resampling,
        dim=(b, n, s),
        inputs=[
            prepared.masses,
            prepared.concentration,
            prepared.charge,
            prepared.required_release_counts,
            buffers[0],
            buffers[2],
            buffers[3],
            buffers[5],
            buffers[6],
            buffers[7],
            prepared.invalid,
            prepared.planning_failed,
            prepared.upstream_invalid,
        ],
        device=prepared.device,
    )
    for kernel, dim, inputs in prepared.field_commits:
        wp.launch(kernel, dim=dim, inputs=inputs, device=prepared.device)
    return prepared.result


def _observe_prepared_resampling_call(
    prepared: _PreparedResamplingCall,
) -> Any:
    """Observe resampling status and return the original particle carrier."""
    if prepared.invalid.numpy()[0] != 0:
        raise ValueError(
            "particles or required_release_counts have invalid values"
        )
    if prepared.planning_failed.numpy()[0] != 0:
        raise ValueError("resampling diagnostic exceeds bound")
    return prepared.result


def resampling_step_gpu(  # noqa: PLR0913
    particles: Any,
    required_release_counts: Any,
    buffers: ResamplingBuffers,
    *,
    radius_cubed_relative_error: float = 1.0,
    mean_radius_relative_error: float = 1.0,
    surface_relative_error: float = 1.0,
    diversity_absolute_error: float = 1.0,
) -> Any:
    """Apply deterministic fixed-capacity resampling equal-weight remapping in
    place.
    """
    prepared = _prepare_resampling_step_gpu(
        particles,
        required_release_counts,
        buffers,
        radius_cubed_relative_error=radius_cubed_relative_error,
        mean_radius_relative_error=mean_radius_relative_error,
        surface_relative_error=surface_relative_error,
        diversity_absolute_error=diversity_absolute_error,
    )
    _enqueue_prepared_resampling_call(prepared)
    return _observe_prepared_resampling_call(prepared)


def _prepare_representative_volume_scaling_step_gpu(  # noqa: C901
    particles: Any,
    provisional_source_demand: Any,
    scaling_required: Any,
    requested_scale: Any,
    minimum_scale: Any,
    minimum_volume: Any,
    resolved_scale: Any,
    *,
    _upstream_invalid: Any | None = None,
) -> _PreparedRepresentativeVolumeScalingCall:
    """Validate metadata, allocate, and pin one private scaling invocation.

    This private setup phase validates fixed schemas but leaves mutable payload
    validation to enqueue and bounded status observation to the observer.
    """
    kind = particle_distribution_code(particles)
    if kind != 3:
        raise ValueError("native exhaustion supports only particle_resolved")
    masses = _field(particles, "masses")
    if not _is_warp_array_like(masses):
        raise TypeError("masses must be a Warp array")
    if masses.ndim != 3:
        raise ValueError("masses must have rank 3")
    if masses.dtype != wp.float64:
        raise ValueError("masses must have dtype float64")
    _require_contiguous_array(masses, "masses")
    b, n, s = tuple(masses.shape)
    if n == 0:
        raise ValueError("particle capacity must be positive")
    if s == 0:
        raise ValueError("species capacity must be positive")
    device = masses.device
    concentration = _field(particles, "population")
    charge = _field(particles, "charge")
    density = _field(particles, "density")
    volume = _field(particles, "volume")
    _validate_array(
        concentration, "concentration", 2, (b, n), wp.float64, device
    )
    _validate_array(charge, "charge", 2, (b, n), wp.float64, device)
    _validate_array(density, "density", 1, (s,), wp.float64, device)
    _validate_array(volume, "volume", 1, (b,), wp.float64, device)
    sidecars = (
        provisional_source_demand,
        scaling_required,
        requested_scale,
        minimum_scale,
        minimum_volume,
        resolved_scale,
    )
    schemas = (
        ("provisional_source_demand", wp.float64),
        ("scaling_required", wp.int32),
        ("requested_scale", wp.float64),
        ("minimum_scale", wp.float64),
        ("minimum_volume", wp.float64),
        ("resolved_scale", wp.float64),
    )
    for (name, dtype), value in zip(schemas, sidecars, strict=True):
        if not _is_warp_array_like(value):
            raise TypeError(f"{name} must be a Warp array")
        if value.dtype != dtype:
            raise TypeError(f"{name} must have dtype {dtype}")
        _validate_array(value, name, 1, (b,), dtype, device)
    all_arrays = [masses, concentration, charge, density, volume, *sidecars]
    for index, left in enumerate(all_arrays):
        for right in all_arrays[index + 1 :]:
            if _ranges_overlap(left, right):
                raise ValueError(
                    "representative scaling arrays must not overlap"
                )
    prepared = _PreparedRepresentativeVolumeScalingCall(
        result=(particles, provisional_source_demand, resolved_scale),
        masses=masses,
        concentration=concentration,
        charge=charge,
        density=density,
        volume=volume,
        provisional_source_demand=provisional_source_demand,
        scaling_required=scaling_required,
        requested_scale=requested_scale,
        minimum_scale=minimum_scale,
        minimum_volume=minimum_volume,
        resolved_scale=resolved_scale,
        dimensions=(b, n, s),
        device=device,
        status=wp.zeros(2, dtype=wp.int32, device=device),
        selected=wp.zeros(b, dtype=wp.int32, device=device),
        upstream_invalid=_validate_prepared_upstream(_upstream_invalid, device),
    )
    return prepared


def _enqueue_scaling_validation(
    prepared: _PreparedRepresentativeVolumeScalingCall,
) -> None:
    """Reset and enqueue complete read-only representative validation."""
    b, n, s = prepared.dimensions
    wp.launch(
        _reset_prepared_scaling_status,
        dim=1,
        inputs=[prepared.status],
        device=prepared.device,
    )
    wp.launch(
        _scan_density_p4,
        dim=s,
        inputs=[prepared.density, prepared.status],
        device=prepared.device,
    )
    if b:
        wp.launch(
            _scan_population,
            dim=b,
            inputs=[
                prepared.masses,
                prepared.concentration,
                prepared.charge,
                prepared.density,
                prepared.volume,
                3,
                prepared.status,
            ],
            device=prepared.device,
        )
    if b:
        wp.launch(
            _scan_representative_volume_scaling,
            dim=(b, n, s),
            inputs=[
                prepared.masses,
                prepared.concentration,
                prepared.charge,
                prepared.density,
                prepared.volume,
                prepared.provisional_source_demand,
                prepared.scaling_required,
                prepared.requested_scale,
                prepared.minimum_scale,
                prepared.minimum_volume,
                prepared.status,
            ],
            device=prepared.device,
        )


def _enqueue_prepared_representative_volume_scaling_call(
    prepared: _PreparedRepresentativeVolumeScalingCall,
) -> tuple[Any, Any, Any]:
    """Enqueue one fixed scaling sequence using only pinned arrays.

    This phase performs no allocation, host readback, synchronization, or
    container lookup. Rollback is not promised after a writer launch.
    """
    _enqueue_scaling_validation(prepared)
    b, n, _ = prepared.dimensions
    if not b:
        return prepared.result
    wp.launch(
        _resolve_representative_volume_selection,
        dim=b,
        inputs=[
            prepared.provisional_source_demand,
            prepared.scaling_required,
            prepared.selected,
            prepared.status,
            prepared.upstream_invalid,
        ],
        device=prepared.device,
    )
    wp.launch(
        _write_resolved_representative_scale,
        dim=b,
        inputs=[
            prepared.selected,
            prepared.requested_scale,
            prepared.resolved_scale,
            prepared.status,
            prepared.upstream_invalid,
        ],
        device=prepared.device,
    )
    wp.launch(
        _apply_representative_volume_scaling,
        dim=(b, n),
        inputs=[
            prepared.concentration,
            prepared.volume,
            prepared.provisional_source_demand,
            prepared.selected,
            prepared.requested_scale,
            prepared.status,
            prepared.upstream_invalid,
        ],
        device=prepared.device,
    )
    return prepared.result


def _observe_prepared_representative_volume_scaling_call(
    prepared: _PreparedRepresentativeVolumeScalingCall,
) -> tuple[Any, Any, Any]:
    """Observe scaling status and return the original caller identities."""
    if prepared.status.numpy()[0] != 0:
        raise ValueError(
            "particles or representative scaling sidecars have invalid values"
        )
    return prepared.result


def representative_volume_scaling_step_gpu(  # noqa: PLR0913
    particles: Any,
    provisional_source_demand: Any,
    scaling_required: Any,
    requested_scale: Any,
    minimum_scale: Any,
    minimum_volume: Any,
    resolved_scale: Any,
) -> tuple[Any, Any, Any]:
    """Scale selected Warp particle-container volumes in place."""
    prepared = _prepare_representative_volume_scaling_step_gpu(
        particles,
        provisional_source_demand,
        scaling_required,
        requested_scale,
        minimum_scale,
        minimum_volume,
        resolved_scale,
    )
    _enqueue_prepared_representative_volume_scaling_call(prepared)
    return _observe_prepared_representative_volume_scaling_call(prepared)
