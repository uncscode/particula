"""Super droplet method for coagulation dynamics.

This module implements a Super Droplet Method for coagulation
dynamics, used to simulate how particles grow through collisions.
"""

from itertools import combinations_with_replacement
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RectBivariateSpline  # type: ignore


def _super_droplet_update_step(
    particle_radius: NDArray[np.float64],
    concentration: NDArray[np.float64],
    single_event_counter: NDArray[np.int64],
    small_index: NDArray[np.int64],
    large_index: NDArray[np.int64],
    collections: NDArray[np.float64] | None = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Update particle radii and concentrations when two particles coagulate.

    This function merges smaller and larger particles by combining their
    volumes and redistributing particle concentrations. The resulting
    radii are computed via volume conservation, and an event counter
    tracks how many coagulation events each particle has undergone.

    Args:
        particle_radius: Array of particle radii (m).
        concentration: Represented droplet counts per slot.
        single_event_counter: Tracks the number of coagulation events
            each particle has experienced in the current iteration.
        small_index: Indices for smaller particles in a coagulation event.
        large_index: Indices for larger particles in a coagulation event.
        collections: Positive integer collections per product for each
            accepted pair. Defaults to one. Counters track used slots.

    Returns:
        An updated array of particle radii (m) following coagulation.
        An updated array representing the concentration of particles.
        An updated array tracking the index-wise number of events.

    Examples:
        ```py
        import numpy as np
        r = np.array([1e-9, 2e-9, 3e-9])
        conc = np.array([100., 50., 75.])
        events = np.zeros_like(r, dtype=int)
        s_idx = np.array([0])
        l_idx = np.array([2])
        out_r, out_c, out_ev = _super_droplet_update_step(
            r, conc, events, s_idx, l_idx)
        # Slot 0 retains 25 parents. Slot 2 holds 75 products.
        ```
    """
    # Multiplicity, not radius, determines which parents supply the batch.
    first = concentration[small_index] >= concentration[large_index]
    donor = np.where(first, small_index, large_index)
    collector = np.where(first, large_index, small_index)
    products = concentration[collector]
    rounds = 1 if collections is None else collections
    debit = rounds * products
    if collections is not None:
        # Multiplying a fractional weight can miss exhaustion by one ULP.
        # Never erase a whole parent or change the one-collection split.
        available = concentration[donor]
        exhausted_batch = (
            (collections > 1)
            & (products != np.floor(products))
            & (np.abs(debit - available) < 1)
            & (np.nextafter(debit, available) == available)
        )
        debit = np.where(exhausted_batch, available, debit)
    remaining = concentration[donor] - debit
    if collections is not None and not np.allclose(
        concentration[donor] - remaining, debit, rtol=1e-7, atol=0
    ):
        raise ValueError("Collection debit cannot be represented accurately.")

    # Shima et al. (2009), §5.1.3. The spherical volume factor cancels.
    donor_volume = np.power(particle_radius[donor], 3, dtype=np.float64)
    product_volume = np.power(particle_radius[collector], 3, dtype=np.float64)
    new_radii = np.cbrt(product_volume + rounds * donor_volume)
    particle_radius[collector] = new_radii
    concentration[donor] = remaining

    # Exhaustion leaves only products. Split whole counts without creating
    # fractional droplets and clear the empty slot for a unit product.
    exhausted = remaining == 0
    if np.any(exhausted):
        count = products[exhausted]
        half = count / 2
        share = np.where(count == np.floor(count), np.floor(half), half)
        concentration[donor[exhausted]] = share
        concentration[collector[exhausted]] = count - share
        particle_radius[donor[exhausted]] = np.where(
            share > 0, new_radii[exhausted], 0.0
        )

    # Increment event counters for both small and large particles
    single_event_counter[small_index] += 1
    single_event_counter[large_index] += 1

    return particle_radius, concentration, single_event_counter


def _event_pairs(
    lower_bin: int,
    upper_bin: int,
    number_in_bins: NDArray[np.int64],
) -> int:
    """Count distinct unordered slot pairs before random matching."""
    lower = int(number_in_bins[lower_bin])
    if lower_bin == upper_bin:
        return lower * (lower - 1) // 2
    return lower * int(number_in_bins[upper_bin])


def _pair_probabilities(
    weighted_kernel: NDArray[np.float64],
    pairs: int,
    trials: int,
    time_step: float,
    volume: float,
    *,
    multiple_collection: bool = False,
) -> NDArray[np.float64]:
    """Scale pair probabilities by the inverse chance of being sampled.

    Each of the disjoint trials stands for pairs/trials possible pairs.
    The kernel includes the larger multiplicity (m³/s). Use the original
    trial count even if some slots already collided in another bin pair.
    See Shima et al. (2009), Eq. 20 and §5.1.3, https://doi.org/10.1002/qj.441.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        probability = weighted_kernel * (pairs / trials) * time_step / volume
    if not np.all(np.isfinite(probability)) or np.any(probability < 0):
        raise ValueError(
            "Collision intensities must be finite and nonnegative."
        )
    if not multiple_collection and np.any(probability > 1):
        raise ValueError("Collision probability exceeds one. Reduce time_step.")
    return probability


# pylint: disable=too-many-positional-arguments, too-many-arguments
def random_choice_indices(
    lower_bin: int,
    upper_bin: int,
    events: int,
    particle_radius: NDArray[np.float64],
    bin_indices: NDArray[np.int64],
    generator: np.random.Generator,
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Select valid particle indices in two bins for coagulation events.

    This function tries to choose `events` valid indices from
    `lower_bin` and `upper_bin`, discarding any particles with radius ≤ 0.
    It uses the provided random generator to perform the sampling
    with replacement if needed.

    Args:
        lower_bin: Index of the lower bin to filter particles from.
        upper_bin: Index of the upper bin to filter particles from.
        events: Number of events (indices) to sample for each bin.
        particle_radius: Array of particle radii; only those > 0
            are considered valid.
        bin_indices: Array of bin labels corresponding to each particle.
        generator: Random number generator used for index selection.

    Returns:
        Indices of particles from the lower bin.
        Indices of particles from the upper bin.

    Examples:
        ```py
        import numpy as np
        rng = np.random.default_rng(123)
        radius = np.array([0.3, 0.1, 0.0, 0.5])
        bins = np.array([0, 0, 1, 1])
        lw_bin, up_bin = random_choice_indices(0, 1, 2, radius, bins, rng)
        # lw_bin -> array of valid picks from bin 0
        # up_bin -> array of valid picks from bin 1
        ```
    """
    try:
        # Directly find the indices where the condition is True
        lower_indices = generator.choice(
            np.flatnonzero((bin_indices == lower_bin) & (particle_radius > 0)),
            events,
            replace=True,
        )
        upper_indices = generator.choice(
            np.flatnonzero((bin_indices == upper_bin) & (particle_radius > 0)),
            events,
            replace=True,
        )
    except ValueError:
        # If no valid indices are found, return empty arrays
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return lower_indices, upper_indices


def _select_random_indices(
    lower_bin: int,
    upper_bin: int,
    events: int,
    number_in_bins: NDArray[np.int64],
    generator: np.random.Generator,
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Randomly choose indices within each bin to represent collision partners.

    Draw without replacement so no slot can collide twice in one batch.
    Within one bin, at most half its slots can supply pairs.

    Args:
        lower_bin: Index for the "smaller" bin.
        upper_bin: Index for the "larger" bin.
        events: How many pairs to select.
        number_in_bins: Array with the count of particles in each bin.
        generator: Random number generator to draw the indices.

    Returns:
        An array of size `events` with random picks from `lower_bin`.
        An array of size `events` with random picks from `upper_bin`.

    Examples:
        ```py
        import numpy as np
        rng = np.random.default_rng(42)
        n_in_bins = np.array([5, 10, 7])
        i_lw, i_up = _select_random_indices(
            lower_bin=0,
            upper_bin=2,
            events=3,
            number_in_bins=n_in_bins,
            generator=rng
        )
        # i_lw -> random indices in [0..4]
        # i_up -> random indices in [0..6]
        ```
    """
    if lower_bin == upper_bin:
        indices = generator.choice(
            number_in_bins[lower_bin], 2 * events, replace=False
        )
        return indices[:events], indices[events:]
    return (
        generator.choice(number_in_bins[lower_bin], events, replace=False),
        generator.choice(number_in_bins[upper_bin], events, replace=False),
    )


def _bin_to_particle_indices(
    lower_indices: NDArray[np.int64],
    upper_indices: NDArray[np.int64],
    lower_bin: int,
    upper_bin: int,
    bin_indices: NDArray[np.int64],
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Map bin-relative indices back to absolute positions in the particle
    array.

    Add the position of each bin's first particle to its local indices.

    Args:
        lower_indices: Relative indices (local to the bin) of smaller
            particles.
        upper_indices: Relative indices (local to the bin) of larger
            particles.
        lower_bin: The bin representing the smaller particles.
        upper_bin: The bin representing the larger particles.
        bin_indices: One bin label per particle in sorted radius order.

    Returns:
        `small_index`: Absolute positions of smaller particles in the
            sorted particle array.
        `large_index`: Absolute positions of the larger particles in
            the sorted array.

    Examples:
        ```py
        import numpy as np
        bins = np.repeat([0, 1, 2], 10)
        lw_rel = np.array([0, 1])
        up_rel = np.array([2, 3])
        # Convert these local indices for bin 1 (start=10) and bin 2 (start=20)
        s_idx, l_idx = _bin_to_particle_indices(lw_rel, up_rel, 1, 2, bins)
        # s_idx -> [10, 11]
        # l_idx -> [22, 23]
        ```
    """
    # Get the start index in the particle array for the lower_bin
    start_index_lower_bin = np.searchsorted(bin_indices, lower_bin)
    # Get the start index in the particle array for the upper_bin
    start_index_upper_bin = np.searchsorted(bin_indices, upper_bin)

    # Calculate the actual particle indices for the lower_bin and upper_bin
    small_index = start_index_lower_bin + lower_indices
    large_index = start_index_upper_bin + upper_indices

    return small_index, large_index


def _filter_valid_indices(
    small_index: NDArray[np.int64],
    large_index: NDArray[np.int64],
    particle_radius: NDArray[np.float64],
    single_event_counter: Optional[NDArray[np.int64]] = None,
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Remove invalid pairs of particles based on radius and optional event
    limit.

    This function checks each pair of `(small_index, large_index)` to ensure
    both have radius > 0. If `single_event_counter` is provided, it further
    enforces that each particle has had < 1 event so far (or you can
    define your own threshold). The pairs failing these checks are removed.

    Args:
        small_index: Indices for the smaller particles in each pair.
        large_index: Indices for the larger particles in each pair.
        particle_radius: Array of radii for each particle.
        single_event_counter: Optional array counting how many events
            each particle has undergone. If provided, only particles with
            counter < 1 pass the filter.

    Returns:
        Filtered `small_index` with only valid pairs.
        Filtered `large_index` that corresponds to valid pairs.

    Examples:
        ```py
        r = np.array([0.1, 0.0, 0.08, 0.02])
        c = np.array([0, 0, 0, 0])
        small_i = np.array([0, 1, 2])
        large_i = np.array([3, 0, 1])
        # Filter out pairs with radius <= 0 or event_counter >= 1
        s_valid, l_valid = _filter_valid_indices(
            small_i, large_i, r, single_event_counter=c
        )
        # Indices with r>0 remain in s_valid, l_valid
        ```
    """
    if single_event_counter is not None:
        # Both particle radius and event counter are used to determine
        # valid indices
        valid_indices = (
            (particle_radius[small_index] > 0)
            & (particle_radius[large_index] > 0)
            & (single_event_counter[small_index] < 1)
            & (single_event_counter[large_index] < 1)
        )
    else:
        # Only particle radius is used to determine valid indices
        valid_indices = (particle_radius[small_index] > 0) & (
            particle_radius[large_index] > 0
        )

    # Return the filtered indices
    return small_index[valid_indices], large_index[valid_indices]


def _coagulation_events(
    small_index: NDArray[np.int64],
    large_index: NDArray[np.int64],
    coagulation_probabilities: NDArray[np.float64],
    generator: np.random.Generator,
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Keep both indices of each accepted Bernoulli trial."""
    # Determine which events occur based on these probabilities
    coagulation_occurs = (
        generator.uniform(low=0, high=1, size=len(coagulation_probabilities))
        < coagulation_probabilities
    )

    # Return the indices of particles that underwent coagulation
    return small_index[coagulation_occurs], large_index[coagulation_occurs]


def _collection_counts(
    intensity: NDArray[np.float64],
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    generator: np.random.Generator,
) -> NDArray[np.float64]:
    """Round each expected collection count using one uniform ticket.

    Require enough donors for either outcome before drawing. Clipping at
    exhaustion would bias the expected number loss (Shima et al., §5.1.3).
    """
    with np.errstate(over="ignore"):
        products = np.minimum(first, second)
        required = np.ceil(intensity) * products
    available = np.maximum(first, second)
    rounded_exhaustion = (
        (products != np.floor(products))
        & np.isfinite(required)
        & (np.abs(required - available) < 1)
        & (np.nextafter(required, available) == available)
    )
    if np.any(intensity > 2**53) or np.any(
        (required > available) & ~rounded_exhaustion
    ):
        raise ValueError("Collection exceeds pair capacity. Reduce time_step.")
    whole = np.floor(intensity)
    tickets = generator.uniform(low=0, high=1, size=len(intensity))
    return whole + (tickets < intensity - whole)


def _bin_particles(
    particle_radius: NDArray[np.float64],
    radius_bins: NDArray[np.float64],
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Divide the sorted particle radii into bins and count how many fall into
    each bin.

    Interior edges belong to the lower bin. Assign radii outside the grid
    to the nearest end bin for grouping.

    Args:
        particle_radius: Array of sorted particle radii.
        radius_bins: Edges used to define the bins.

    Returns:
        `number_in_bins`: Counts of how many radii lie in each bin.
        `bin_indices`: The bin index assigned to each particle.

    Examples:
        ```py
        import numpy as np
        rad = np.array([1e-9, 1.5e-9, 2e-9, 5e-9])
        bin_edges = np.array([1e-9, 2e-9, 3e-9, 1e-8])
        n_in_bins, bin_idx = _bin_particles(rad, bin_edges)
        # n_in_bins -> [3, 0, 1]
        # bin_idx -> [0, 0, 0, 2]
        ```
    """
    if np.any(np.diff(radius_bins) < 0):
        raise ValueError("Radius bins must be in increasing order.")
    bin_indices = np.digitize(particle_radius, radius_bins, right=True) - 1
    # A monodisperse resolved population can have just one kernel node.
    bin_count = max(1, len(radius_bins) - 1)
    bin_indices = np.clip(bin_indices, 0, bin_count - 1)
    number_in_bins = np.bincount(bin_indices, minlength=bin_count)
    return number_in_bins, bin_indices


def _get_bin_pairs(
    bin_indices: NDArray[np.int64],
) -> list[Tuple[int, int]]:
    """Produce the list of all unique (binA, binB) pairs using combinations
    with replacement.

    This function is useful when we want to iterate over all bin pairs
    (including binA == binB) for collision computations. The combination
    ensures each pair is returned only once.

    Args:
        bin_indices: Array of bin indices for each particle (though
            only the unique values matter).

    Returns:
        A list of (lower_bin, upper_bin) pairs covering all unique
            bins in `bin_indices`.

    Examples:
        ```py
        bins = np.array([0, 0, 1, 2, 2])
        pairs = _get_bin_pairs(bins)
        # pairs -> [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        ```
    """
    unique_bins = np.unique(bin_indices)
    return list(combinations_with_replacement(unique_bins, 2))


def _active_slots(
    radius: NDArray[np.float64], count: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Exclude inactive slots before counting possible pairs."""
    if radius.ndim != 1 or radius.shape != count.shape:
        raise ValueError("Radii and counts must be matching vectors.")
    for values in (radius, count):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Radii and counts must be finite and nonnegative.")
    return np.flatnonzero((radius > 0) & (count > 0))


def _kernel_interpolator(
    kernel: NDArray[np.float64], kernel_radius: NDArray[np.float64]
) -> RectBivariateSpline:
    """Validate the supplied kernel grid and build a bilinear lookup."""
    if not np.all(np.isfinite(kernel)) or np.any(kernel < 0):
        raise ValueError("Kernel entries must be finite and nonnegative.")
    if (
        kernel_radius.ndim != 1
        or kernel_radius.size < 2
        or not np.all(np.isfinite(kernel_radius))
    ):
        raise ValueError("Supply at least two finite kernel radii.")
    if kernel.shape != (kernel_radius.size, kernel_radius.size):
        raise ValueError("Kernel shape must match the square radius grid.")
    # Linear basis weights preserve nonnegative rates, even on coarse grids.
    return RectBivariateSpline(kernel_radius, kernel_radius, kernel, kx=1, ky=1)


# pylint: disable=too-many-positional-arguments, too-many-arguments, too-many-locals
def get_super_droplet_coagulation_step(
    particle_radius: NDArray[np.float64],
    particle_concentration: NDArray[np.float64],
    kernel: NDArray[np.float64],
    kernel_radius: NDArray[np.float64],
    volume: float,
    time_step: float,
    random_generator: np.random.Generator,
    *,
    multiple_collection: bool = False,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Carry out one time-step of super-droplet-based coagulation.

    Randomly match disjoint slots within each pair of radius bins. Scale
    each probability by the larger represented count and by the ratio of
    all possible pairs to sampled pairs. Process bin pairs in random order.
    Each slot can participate in only one accepted pair per step, so
    choose short steps where competing encounters are rare.

    Only slots with positive radius and count participate. Whole equal
    counts split into integer product counts, with an empty slot for a
    unit pair. Fractional equal weights split evenly. Kernel interpolation
    is bilinear with radii clamped to the grid for lookup only.

    Args:
        particle_radius: Array of particle radii (m).
        particle_concentration: Nonnegative represented counts per slot.
        kernel: Symmetric pair kernels (m³/s) on the square radius grid.
        kernel_radius: At least two increasing radius nodes (m).
        volume: System volume or domain size in m³.
        time_step: The length of this coagulation iteration in seconds.
        random_generator: Random number generator for sampling collisions.
        multiple_collection: By default reject probabilities above one.
            If true, stochastically round the expected collections per
            member of the less numerous group. The other group must
            supply even the rounded-up batch without clipping.

    Returns:
        Updated radii and represented counts in the original slot order.
        Both input arrays are left unchanged.

    Raises:
        ValueError: For invalid inputs, unrepresentable updates or a trial
            exceeding the selected mode capacity.
            Reduce the step in the latter case. Random draws are not undone.

    Examples:
        ```py
        import numpy as np
        from numpy.random import default_rng
        radius = np.array([1e-9, 2e-9, 5e-9])
        conc = np.array([100., 50., 10.])
        ker_vals = np.full((4, 4), 1e-15)
        ker_r = np.array([1e-9, 2e-9, 3e-9, 5e-9])
        rng = default_rng(42)
        r_new, c_new = get_super_droplet_coagulation_step(
            radius, conc, ker_vals, ker_r, 1e-3, 1.0, rng)
        # r_new, c_new have updated values after one super droplet
        # coagulation step.
        ```

    References:
        Shima et al. (2009), Eqs. (12)–(20) and §5.1.3,
        https://doi.org/10.1002/qj.441.
    """
    if not isinstance(multiple_collection, (bool, np.bool_)):
        raise ValueError("multiple_collection must be a boolean.")
    radius = np.asarray(particle_radius, dtype=np.float64).copy()
    count = np.asarray(particle_concentration, dtype=np.float64).copy()
    active = _active_slots(radius, count)
    if (
        not np.isfinite(volume)
        or volume <= 0
        or not np.isfinite(time_step)
        or time_step < 0
    ):
        raise ValueError(
            "Require finite positive volume and nonnegative time_step."
        )
    if time_step == 0 or active.size < 2:
        return radius, count

    interp_kernel = _kernel_interpolator(kernel, kernel_radius)
    slots = active[np.argsort(radius[active])]
    number_in_bins, bin_indices = _bin_particles(radius[slots], kernel_radius)
    pair_indices = _get_bin_pairs(bin_indices)
    random_generator.shuffle(pair_indices)
    single_event_counter = np.zeros_like(radius, dtype=int)

    for lower_bin, upper_bin in pair_indices:
        pairs = _event_pairs(lower_bin, upper_bin, number_in_bins)
        if not pairs:
            continue
        trials = int(
            number_in_bins[lower_bin] // 2
            if lower_bin == upper_bin
            else min(number_in_bins[lower_bin], number_in_bins[upper_bin])
        )
        local_i, local_j = _select_random_indices(
            lower_bin, upper_bin, trials, number_in_bins, random_generator
        )
        i, j = _bin_to_particle_indices(
            local_i, local_j, lower_bin, upper_bin, bin_indices
        )
        i, j = _filter_valid_indices(
            slots[i], slots[j], radius, single_event_counter
        )
        if not i.size:
            continue
        kernel_values = interp_kernel.ev(radius[i], radius[j])
        with np.errstate(over="ignore"):
            weighted = kernel_values * np.maximum(count[i], count[j])
        probabilities = _pair_probabilities(
            weighted,
            pairs,
            trials,
            time_step,
            volume,
            multiple_collection=multiple_collection,
        )
        if multiple_collection:
            if np.any((kernel_values > 0) & (probabilities == 0)):
                raise ValueError("Positive collision intensity underflowed.")
            collections = _collection_counts(
                probabilities, count[i], count[j], random_generator
            )
            accepted = collections > 0
            try:
                with np.errstate(over="raise", under="raise", invalid="raise"):
                    _super_droplet_update_step(
                        radius,
                        count,
                        single_event_counter,
                        i[accepted],
                        j[accepted],
                        collections[accepted],
                    )
            except FloatingPointError as error:
                raise ValueError(
                    "Unrepresentable collection update."
                ) from error
        else:
            i, j = _coagulation_events(i, j, probabilities, random_generator)
            _super_droplet_update_step(
                radius, count, single_event_counter, i, j
            )

    return radius, count
