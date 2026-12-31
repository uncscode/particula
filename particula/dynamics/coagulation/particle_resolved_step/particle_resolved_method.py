"""Particle-resolved coagulation helpers with bounded kernel interpolation."""

from typing import Callable, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator  # type: ignore

from particula.dynamics.coagulation._optimized_cpu import (
    DEFAULT_TILE_SIZE,
    validate_algorithm_mode,
)

from .super_droplet_method import (
    _bin_particles,
    _get_bin_pairs,
)


def get_particle_resolved_update_step(
    particle_radius: NDArray[np.float64],
    loss: NDArray[np.float64],
    gain: NDArray[np.float64],
    small_index: NDArray[np.int64],
    large_index: NDArray[np.int64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Update particle radii and track losses and gains from coagulation.

    Smaller particles indexed by ``small_index`` are removed and their radii
    recorded in ``loss``. The corresponding larger particles indexed by
    ``large_index`` grow to conserve volume, and their original radii are
    stored in ``gain``.

    Args:
        particle_radius: Radii of all particles. Modified in place.
        loss: Array that records radii of particles removed by coagulation.
        gain: Array that records radii of particles that absorbed others.
        small_index: Indices of smaller particles in each coagulation pair.
        large_index: Indices of larger particles in each coagulation pair.

    Returns:
        Updated particle radii, loss, and gain arrays after coagulation.
    """
    # Step 1: Calculate base volumes from pre-update radii.
    base_volume = np.power(particle_radius, 3, dtype=np.float64)
    small_volume = base_volume[small_index].copy()
    base_volume[small_index] = 0
    np.add.at(base_volume, large_index, small_volume)

    # Step 2: Save out the loss and gain of particles before modifying radii.
    loss[small_index] = particle_radius[small_index]
    gain[large_index] = particle_radius[large_index]

    # Step 3: Recompute all radii from accumulated volumes.
    particle_radius[:] = np.cbrt(base_volume)

    return particle_radius, loss, gain


def _make_bilinear_interpolator(
    kernel: NDArray[np.float64],
    kernel_radius: NDArray[np.float64],
) -> tuple[
    Callable[[float, float], float],
    Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
]:
    """Build exact NumPy scalar and vectorized 2D bilinear interpolators.

    Matches ``RegularGridInterpolator(method="linear", bounds_error=False,
    fill_value=0.0)`` on non-finite-cleaned ``kernel`` without per-call SciPy
    validation overhead.
    """
    grid = np.asarray(kernel_radius, dtype=np.float64)
    if np.shape(kernel) != (grid.size, grid.size):
        raise ValueError(
            f"Expected kernel shape ({grid.size}, {grid.size}), "
            f"got {np.shape(kernel)}"
        )
    cleaned = np.where(np.isfinite(kernel), kernel, 0.0)
    n_g = grid.size
    g_min = float(grid[0])
    g_max = float(grid[-1])
    span = np.diff(grid)

    def eval_scalar(x: float, y: float) -> float:
        if not (g_min <= x <= g_max and g_min <= y <= g_max):
            return 0.0
        ix = int(np.searchsorted(grid, x, side="right")) - 1
        # In-bounds right insertion only needs clipping at the last node.
        if ix > n_g - 2:
            ix = n_g - 2
        iy = int(np.searchsorted(grid, y, side="right")) - 1
        if iy > n_g - 2:
            iy = n_g - 2
        # Divide directly by grid span so grid endpoints yield exact 0.0 / 1.0
        # weights matching SciPy's RegularGridInterpolator.
        tx = (x - float(grid[ix])) / float(span[ix])
        ty = (y - float(grid[iy])) / float(span[iy])
        v00 = float(cleaned[ix, iy])
        v10 = float(cleaned[ix + 1, iy])
        v01 = float(cleaned[ix, iy + 1])
        v11 = float(cleaned[ix + 1, iy + 1])
        return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (
            v01 * (1.0 - tx) + v11 * tx
        ) * ty

    def eval_array(
        x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        in_bounds = (x >= g_min) & (x <= g_max) & (y >= g_min) & (y <= g_max)
        if not np.any(in_bounds):
            return np.zeros(x.shape, dtype=np.float64)
        ix = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, n_g - 2)
        iy = np.clip(np.searchsorted(grid, y, side="right") - 1, 0, n_g - 2)
        tx = (x - grid[ix]) / span[ix]
        ty = (y - grid[iy]) / span[iy]
        v00 = cleaned[ix, iy]
        v10 = cleaned[ix + 1, iy]
        v01 = cleaned[ix, iy + 1]
        v11 = cleaned[ix + 1, iy + 1]
        val = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (
            v01 * (1.0 - tx) + v11 * tx
        ) * ty
        if not np.all(in_bounds):
            val = np.where(in_bounds, val, 0.0)
        return val

    return eval_scalar, eval_array


_IndexKernel = Callable[
    [NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]
]


def _direct_tile(
    evaluate: _IndexKernel,
    left: NDArray[np.int64],
    right: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Evaluate a rectangular tile in scan order, leaving self-rates zero."""
    first = np.repeat(left, right.size)
    second = np.tile(right, left.size)
    distinct = first != second
    tile = np.zeros(first.size, dtype=np.float64)
    if not np.any(distinct):
        return tile.reshape(left.size, right.size)
    first, second = first[distinct], second[distinct]
    rates = np.asarray(evaluate(first, second))
    if (
        rates.shape != first.shape
        or rates.dtype.kind not in "fiu"
        or not np.all(np.isfinite(rates))
        or np.any(rates < 0)
    ):
        raise ValueError("invalid direct slot-pair rates")
    tile[distinct] = rates
    return tile.reshape(left.size, right.size)


def _sample_direct_rates(
    evaluate: _IndexKernel,
    small: NDArray[np.int64],
    large: NDArray[np.int64],
    first: NDArray[np.int64],
    second: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Replay each selected tile once, preserving the scan's fallback path."""
    # One near-neutral pair can force a whole tile to use the reference law.
    # Rebatching just the draws could then exceed the bound by roundoff.
    # Use the original sorted members, including donors consumed since then.
    rows = np.searchsorted(small, first)
    cols = np.searchsorted(large, second)
    size = DEFAULT_TILE_SIZE
    width = (large.size + size - 1) // size
    tile_ids = (rows // size) * width + cols // size
    order = np.argsort(tile_ids)
    starts = np.flatnonzero(np.diff(tile_ids[order])) + 1
    result = np.empty(first.size, dtype=np.float64)
    for draws in np.split(order, starts):
        row, col = divmod(tile_ids[draws[0]], width)
        i, j = row * size, col * size
        tile = _direct_tile(evaluate, small[i : i + size], large[j : j + size])
        result[draws] = tile[rows[draws] - i, cols[draws] - j]
    return result


def _direct_bounds(
    members: dict[int, NDArray[np.int64]],
    bin_pairs: list[tuple[int, int]],
    evaluate: _IndexKernel,
    time_step: float,
    volume: float,
) -> dict[tuple[int, int], float]:
    """Bound every selectable index pair before drawing, in bounded tiles."""
    bounds = {}
    for lo, hi in bin_pairs:
        small, large = members.get(lo), members.get(hi)
        if small is None or large is None:
            continue
        # Radius extrema need not maximize a charge-dependent rate. Within
        # one bin either orientation can be drawn, but self-pairs cannot.
        maximum = 0.0
        for i in range(0, small.size, DEFAULT_TILE_SIZE):
            left = small[i : i + DEFAULT_TILE_SIZE]
            for j in range(0, large.size, DEFAULT_TILE_SIZE):
                right = large[j : j + DEFAULT_TILE_SIZE]
                rates = _direct_tile(evaluate, left, right)
                maximum = max(maximum, float(np.max(rates)))

        # Removing donors can only reduce the trial count per largest bin
        # size. Follow the exact-matrix work limit without clipping the rate.
        pairs = small.size * large.size
        if lo == hi:
            pairs = small.size * (large.size - 1) // 2
        if maximum * time_step * pairs / volume > 10 * max(
            small.size, large.size
        ):
            raise ValueError(
                "direct resolved coagulation requires a smaller timestep"
            )
        bounds[lo, hi] = maximum
    return bounds


def _particle_resolved_step_optimized(  # noqa: C901
    particle_radius: NDArray[np.float64],
    kernel: NDArray[np.float64],
    kernel_radius: NDArray[np.float64],
    volume: float,
    time_step: float,
    random_generator: np.random.Generator,
    kernel_func: Optional[
        Callable[
            [NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]
        ]
    ] = None,
    kernel_index_func: Optional[_IndexKernel] = None,
    *,
    exact_pair_rates: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.int64]:
    """Optimized stochastic coagulation step with identical sampling law.

    Pre-groups active particles by bin, tracks consumed donor slots in an
    O(1)-lookup boolean array instead of scanning all particles and calling
    ``np.setdiff1d`` on every bin pair, caches clean-bin extrema, and uses a
    zero-overhead NumPy bilinear interpolator. Preserves the exact bin-pair
    order, sorted candidate arrays, and RNG draw sequence of the reference.
    """
    _, bin_indices = _bin_particles(particle_radius, kernel_radius)
    pair_indices = _get_bin_pairs(bin_indices=bin_indices)

    # Pre-group positive-radius particle indices per bin once (preserving the
    # exact sorted order returned by np.flatnonzero).
    valid_idx = np.flatnonzero(particle_radius > 0)
    valid_bins = bin_indices[valid_idx]
    order = np.argsort(valid_bins, kind="stable")
    sorted_idx = valid_idx[order]
    sorted_bins = valid_bins[order]
    if sorted_bins.size:
        uniq_b, starts, counts = np.unique(
            sorted_bins, return_index=True, return_counts=True
        )
        bin_members: dict[int, NDArray[np.int64]] = {
            int(b): sorted_idx[s : s + c].astype(np.int64, copy=False)
            for b, s, c in zip(uniq_b, starts, counts, strict=True)
        }
    else:
        bin_members = {}

    if exact_pair_rates is not None:
        rates = np.asarray(exact_pair_rates)
        if (
            rates.shape != (particle_radius.size, particle_radius.size)
            or rates.dtype.kind not in "fiu"
            or not np.all(np.isfinite(rates))
            or np.any(rates < 0)
            or np.any(rates.diagonal())
            or not np.array_equal(rates, rates.T)
        ):
            raise ValueError("invalid symmetric slot-pair rate matrix")
        for lo, hi in pair_indices:
            small = bin_members.get(int(lo))
            large = bin_members.get(int(hi))
            if small is not None and large is not None:
                pairs = small.size * large.size
                if lo == hi:
                    pairs = small.size * (large.size - 1) // 2
                majorant = float(np.max(rates[np.ix_(small, large)]))
                if majorant * time_step * pairs / volume > 10 * max(
                    small.size, large.size
                ):
                    raise ValueError(
                        "exact resolved coagulation requires a smaller timestep"
                    )

    interp_scalar: Optional[Callable[[float, float], float]] = None
    interp_array: Optional[
        Callable[
            [NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]
        ]
    ] = None
    fallback_interp: Optional[RegularGridInterpolator] = None
    if (
        exact_pair_rates is None
        and kernel_func is None
        and kernel_index_func is None
    ):
        if (
            kernel_radius.size >= 2
            and np.all(np.isfinite(kernel_radius))
            and np.all(np.diff(kernel_radius) > 0)
        ):
            interp_scalar, interp_array = _make_bilinear_interpolator(
                kernel, kernel_radius
            )
        else:
            fallback_interp = _interpolate_kernel(kernel, kernel_radius)

    # Cache per-bin extrema for clean bins (large_indices never removes
    # consumed particles in the reference algorithm).
    bin_min_r = {
        b: float(np.min(particle_radius[m])) for b, m in bin_members.items()
    }
    bin_max_r = {
        b: float(np.max(particle_radius[m])) for b, m in bin_members.items()
    }
    bounds = (
        _direct_bounds(
            bin_members, pair_indices, kernel_index_func, time_step, volume
        )
        if kernel_index_func is not None and exact_pair_rates is None
        else {}
    )
    bin_dirty = {b: False for b in bin_members}
    consumed = np.zeros(particle_radius.size, dtype=bool)

    small_chunks: list[NDArray[np.int64]] = []
    large_chunks: list[NDArray[np.int64]] = []

    for lower_bin, upper_bin in pair_indices:
        lb = int(lower_bin)
        ub = int(upper_bin)
        sm_all = bin_members.get(lb)
        large_indices = bin_members.get(ub)
        if sm_all is None or large_indices is None:
            continue
        if bin_dirty[lb]:
            small_indices = sm_all[~consumed[sm_all]]
            if small_indices.size == 0:
                continue
            small_sample = float(np.min(particle_radius[small_indices]))
        else:
            small_indices = sm_all
            small_sample = bin_min_r[lb]

        large_sample = bin_max_r[ub]
        if exact_pair_rates is not None:
            max_kernel_val = float(
                np.max(exact_pair_rates[np.ix_(small_indices, large_indices)])
            )
        elif kernel_index_func is not None:
            max_kernel_val = bounds[lb, ub]
        elif kernel_func is None:
            if interp_scalar is not None:
                max_kernel_val = interp_scalar(small_sample, large_sample)
            else:
                if fallback_interp is None:
                    raise ValueError("Kernel interpolator is not initialized.")
                max_kernel_val = float(
                    fallback_interp(
                        np.array([[small_sample, large_sample]])
                    ).item()
                )
        else:
            max_kernel_val = float(
                np.atleast_1d(
                    np.asarray(
                        kernel_func(
                            np.asarray([small_sample], dtype=np.float64),
                            np.asarray([large_sample], dtype=np.float64),
                        ),
                        dtype=np.float64,
                    )
                ).item()
            )

        n_small = small_indices.size
        n_large = large_indices.size
        events_count: float = (
            n_small * (n_large - 1) / 2
            if lb == ub
            else float(n_small * n_large)
        )
        events = int(np.ceil(events_count))

        tests = int(np.ceil(max_kernel_val * time_step * events / volume))
        if tests <= 0 or events == 0:
            continue
        max_tests = max(n_small, n_large) * 10
        if not bounds:
            tests = min(tests, max_tests)

        replace_in_pool = tests > n_small
        small_index = random_generator.choice(  # type: ignore
            small_indices, size=tests, replace=bool(replace_in_pool)
        )
        if lb == ub:
            self_position = np.searchsorted(large_indices, small_index)
            partner_position = random_generator.integers(
                n_large - 1, size=tests
            )
            partner_position += partner_position >= self_position
            large_index = large_indices[partner_position]
        else:
            large_index = random_generator.choice(large_indices, tests)

        if exact_pair_rates is not None:
            kernel_value = exact_pair_rates[small_index, large_index]
        elif kernel_index_func is not None:
            kernel_value = _sample_direct_rates(
                kernel_index_func,
                sm_all,
                large_indices,
                small_index,
                large_index,
            )
        elif kernel_func is None:
            if interp_array is not None:
                kernel_value = interp_array(
                    particle_radius[small_index],
                    particle_radius[large_index],
                )
            else:
                if fallback_interp is None:
                    raise ValueError("Kernel interpolator is not initialized.")
                kernel_value = fallback_interp(
                    np.column_stack(
                        (
                            particle_radius[small_index],
                            particle_radius[large_index],
                        )
                    )
                )
        else:
            kernel_value = np.atleast_1d(
                np.asarray(
                    kernel_func(
                        particle_radius[small_index],
                        particle_radius[large_index],
                    ),
                    dtype=np.float64,
                )
            )

        if kernel_value.ndim > 1:
            kernel_value = np.diagonal(kernel_value)

        coagulation_probabilities = _calculate_probabilities(
            kernel_value, time_step, events, tests, volume, direct=bool(bounds)
        )

        valid_indices = np.flatnonzero(  # type: ignore
            random_generator.uniform(size=tests) < coagulation_probabilities
        )
        if valid_indices.size == 0:
            continue

        small_valid = small_index[valid_indices]
        large_valid = large_index[valid_indices]
        swap = particle_radius[small_valid] > particle_radius[large_valid]
        if np.any(swap):
            small_valid, large_valid = (
                np.where(swap, large_valid, small_valid),
                np.where(swap, small_valid, large_valid),
            )
        _, unique_index = np.unique(small_valid, return_index=True)
        small_accepted = small_valid[unique_index]
        large_accepted = large_valid[unique_index]
        if small_accepted.size:
            consumed[small_accepted] = True
            for touched_bin in np.unique(bin_indices[small_accepted]):
                bin_dirty[int(touched_bin)] = True
            small_chunks.append(small_accepted)
            large_chunks.append(large_accepted)

    if small_chunks:
        small_index_total = np.concatenate(small_chunks)
        large_index_total = np.concatenate(large_chunks)
    else:
        small_index_total = np.array([], dtype=np.int64)
        large_index_total = np.array([], dtype=np.int64)

    small_index_total, large_index_total = _final_coagulation_state(
        small_index_total, large_index_total, particle_radius
    )
    return np.column_stack([small_index_total, large_index_total])


# pylint: disable=too-many-positional-arguments, too-many-arguments
# pylint: disable=too-many-locals
def get_particle_resolved_coagulation_step(  # noqa: C901
    particle_radius: NDArray[np.float64],
    kernel: NDArray[np.float64],
    kernel_radius: NDArray[np.float64],
    volume: float,
    time_step: float,
    random_generator: np.random.Generator,
    kernel_func: Optional[
        Callable[
            [NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]
        ]
    ] = None,
    kernel_index_func: Optional[_IndexKernel] = None,
    *,
    exact_pair_rates: Optional[NDArray[np.float64]] = None,
    algorithm_mode: str = "optimized",
) -> NDArray[np.int64]:
    """Perform one stochastic coagulation step for a particle population.

    Particles are binned by radius, kernel values are interpolated for each
    bin pair, and random trials determine which collisions occur. Returned
    indices describe which small particles merged into which large particles.

    Args:
        particle_radius: Radii of particles that may coagulate.
        kernel: Two-dimensional coagulation kernel aligned to ``kernel_radius``.
        kernel_radius: Radii that define kernel grid points.
        volume: System volume in cubic meters.
        time_step: Duration of the coagulation step in seconds.
        random_generator: NumPy random generator used for sampling.
        kernel_func: Optional callable for direct kernel evaluation. When
            provided, it is called with ``(r_small, r_large)`` inputs and
            should return a 1D array of kernel values.
        exact_pair_rates: Optional actual slot-pair matrix for both trial bounds
            and acceptance, with zero diagonal and units m³/s.
        kernel_index_func: Optional callable for direct kernel evaluation
            using particle indices. When provided, it is called with
            ``(small_index, large_index)`` arrays and should return a 1D
            array of finite nonnegative rates in m³/s. Rates must represent
            the same physical law across batches, allowing for floating-point
            roundoff. The callback must reproduce its rates for the same
            ordered tile of pairs. The selector scans all distinct pairs in
            tiles before sampling and replays selected tiles for acceptance.
            Takes precedence over ``kernel_func``.
        algorithm_mode: Implementation mode: ``"optimized"`` (default,
            pre-indexed bin members and NumPy bilinear interpolation with
            identical RNG sequence) or ``"reference"`` (original textbook
            per-bin scan and SciPy ``RegularGridInterpolator``).

    Returns:
        Array of shape ``(n, 2)`` with ``[small_index, large_index]`` pairs
        describing coagulation events.

    Raises:
        ValueError: If direct index rates are invalid or the trial budget
            requires a smaller timestep.
    """
    mode = validate_algorithm_mode(algorithm_mode)
    if kernel_index_func is not None and exact_pair_rates is None:
        # NumPy float32 scalars can round the trial bound down even though
        # acceptance uses float64 arrays. Use the same precision throughout.
        volume = float(volume)
        time_step = float(time_step)
    if mode == "optimized":
        return _particle_resolved_step_optimized(
            particle_radius=particle_radius,
            kernel=kernel,
            kernel_radius=kernel_radius,
            volume=volume,
            time_step=time_step,
            random_generator=random_generator,
            kernel_func=kernel_func,
            kernel_index_func=kernel_index_func,
            exact_pair_rates=exact_pair_rates,
        )
    # Step 1: Bin the particles based on their radii into corresponding kernel
    # bins
    _, bin_indices = _bin_particles(particle_radius, kernel_radius)

    # Step 2: Precompute unique bin pairs for efficient coagulation
    pair_indices = _get_bin_pairs(bin_indices=bin_indices)

    if exact_pair_rates is not None:
        rates = np.asarray(exact_pair_rates)
        if (
            rates.shape != (particle_radius.size, particle_radius.size)
            or rates.dtype.kind not in "fiu"
            or not np.all(np.isfinite(rates))
            or np.any(rates < 0)
            or np.any(rates.diagonal())
            or not np.array_equal(rates, rates.T)
        ):
            raise ValueError("invalid symmetric slot-pair rate matrix")
        # Bound work before consuming any random draws. Removing candidates
        # later can only lower the number of trials per largest bin size.
        for lo, hi in pair_indices:
            small = np.flatnonzero((bin_indices == lo) & (particle_radius > 0))
            large = np.flatnonzero((bin_indices == hi) & (particle_radius > 0))
            if small.size and large.size:
                pairs = small.size * large.size
                if lo == hi:
                    pairs = small.size * (large.size - 1) // 2
                majorant = np.max(rates[np.ix_(small, large)])
                if majorant * time_step * pairs / volume > 10 * max(
                    small.size, large.size
                ):
                    raise ValueError(
                        "exact resolved coagulation requires a smaller timestep"
                    )

    bounds = {}
    if kernel_index_func is not None and exact_pair_rates is None:
        members = {
            int(b): np.flatnonzero((bin_indices == b) & (particle_radius > 0))
            for b in np.unique(bin_indices[particle_radius > 0])
        }
        bounds = _direct_bounds(
            members, pair_indices, kernel_index_func, time_step, volume
        )

    # Step 3: Interpolate the coagulation kernel for efficient lookups during
    # the coagulation process (unless a direct kernel callable is provided)
    interp_kernel: Optional[RegularGridInterpolator] = None
    if (
        exact_pair_rates is None
        and kernel_func is None
        and kernel_index_func is None
    ):
        interp_kernel = _interpolate_kernel(kernel, kernel_radius)

    # Create output arrays to store the indices of small and large particles
    # involved in coagulation events
    small_index_total = np.array([], dtype=np.int64)
    large_index_total = np.array([], dtype=np.int64)

    # Step 4: Iterate over each bin pair to calculate potential coagulation
    # events
    for lower_bin, upper_bin in pair_indices:
        # Get indices of particles in the current bin and filter out any that
        # have already coagulated
        small_indices = np.flatnonzero(
            (bin_indices == lower_bin) & (particle_radius > 0)
        )
        small_indices = np.setdiff1d(small_indices, small_index_total)

        large_indices = np.flatnonzero(
            (bin_indices == upper_bin) & (particle_radius > 0)
        )

        # Skip to the next bin pair if there are no particles in one or
        # both bins
        if len(small_indices) == 0 or len(large_indices) == 0:
            continue

        # Step 5: Retrieve the maximum kernel value for the current bin pair
        small_sample = np.min(particle_radius[small_indices])
        large_sample = np.max(particle_radius[large_indices])
        if exact_pair_rates is not None:
            kernel_values = np.atleast_1d(
                np.max(exact_pair_rates[np.ix_(small_indices, large_indices)])
            )
        elif kernel_index_func is not None:
            kernel_values = np.atleast_1d(bounds[lower_bin, upper_bin])
        elif kernel_func is None:
            if interp_kernel is None:
                raise ValueError("Kernel interpolator is not initialized.")
            kernel_values = interp_kernel(
                np.array([[small_sample, large_sample]])
            )
        else:
            kernel_values = np.atleast_1d(
                np.asarray(
                    kernel_func(
                        np.asarray([small_sample], dtype=np.float64),
                        np.asarray([large_sample], dtype=np.float64),
                    ),
                    dtype=np.float64,
                )
            )

        # Step 6: Calculate the number of possible coagulation events
        # between small and large particles
        events_count: float = float(len(small_indices) * len(large_indices))
        if lower_bin == upper_bin:
            events_count = len(small_indices) * (len(large_indices) - 1) / 2
        events = int(np.ceil(events_count))

        # Step 7: Determine the number of coagulation tests to run based
        # on kernel value and system parameters
        tests = int(np.ceil(kernel_values.item() * time_step * events / volume))
        if tests <= 0 or events == 0:
            continue
        # Cap tests to prevent memory issues when particles are outside
        # the kernel radius range (which can cause inflated kernel values)
        max_tests = max(len(small_indices), len(large_indices)) * 10
        if not bounds:
            tests = min(tests, max_tests)

        # Step 8: Randomly select small and large particle pairs for
        # coagulation tests
        replace_in_pool = tests > len(small_indices)
        small_index = random_generator.choice(  # type: ignore
            small_indices, size=tests, replace=bool(replace_in_pool)
        )
        if lower_bin == upper_bin:
            # events_count already excludes self-pairs. Sample uniformly from
            # the other N-1 particles instead of rejecting self-trials later,
            # which would suppress the physical rate by (N-1)/N.
            self_position = np.searchsorted(large_indices, small_index)
            partner_position = random_generator.integers(
                len(large_indices) - 1, size=tests
            )
            partner_position += partner_position >= self_position
            large_index = large_indices[partner_position]
        else:
            large_index = random_generator.choice(large_indices, tests)

        # Step 9: Calculate the kernel value for the selected particle pairs
        if exact_pair_rates is not None:
            kernel_value = exact_pair_rates[small_index, large_index]
        elif kernel_index_func is not None:
            kernel_value = _sample_direct_rates(
                kernel_index_func,
                members[lower_bin],
                members[upper_bin],
                small_index,
                large_index,
            )
        elif kernel_func is None:
            if interp_kernel is None:
                raise ValueError("Kernel interpolator is not initialized.")
            kernel_value = interp_kernel(
                np.column_stack(
                    (
                        particle_radius[small_index],
                        particle_radius[large_index],
                    )
                )
            )
        else:
            kernel_value = np.atleast_1d(
                np.asarray(
                    kernel_func(
                        particle_radius[small_index],
                        particle_radius[large_index],
                    ),
                    dtype=np.float64,
                )
            )

        # Handle diagonal elements if necessary (for single pair coagulation)
        if kernel_value.ndim > 1:
            kernel_value = np.diagonal(kernel_value)

        # Step 10: Calculate coagulation probabilities for each selected pair
        coagulation_probabilities = _calculate_probabilities(
            kernel_value, time_step, events, tests, volume, direct=bool(bounds)
        )

        # Step 11: Determine which coagulation events occur based on
        # random uniform sampling
        valid_indices = np.flatnonzero(  # type: ignore
            random_generator.uniform(size=tests) < coagulation_probabilities
        )

        # Orient actual pairs before enforcing uniqueness. A radius bin can
        # contain both sizes; letting one ion appear as both donor and receiver
        # would join two repelling aerosols through an artificial merge chain.
        swap = particle_radius[small_index] > particle_radius[large_index]
        small_index, large_index = (
            np.where(swap, large_index, small_index),
            np.where(swap, small_index, large_index),
        )
        # Step 12: Ensure each small particle only coagulates with one large.
        _, unique_index = np.unique(
            small_index[valid_indices], return_index=True
        )
        # Valid and unique indices are selected for coagulation,
        # non-unique indices should happen rarely.
        small_index = small_index[valid_indices][unique_index]
        large_index = large_index[valid_indices][unique_index]

        # Step 13: Save the coagulation events
        small_index_total = np.append(small_index_total, small_index)
        large_index_total = np.append(large_index_total, large_index)

    # Step 14: Resolve any series of coagulation events that involve the same
    # particles multiple times
    small_index_total, large_index_total = _final_coagulation_state(
        small_index_total, large_index_total, particle_radius
    )

    # Step 15: Combine small and large indices into pairs representing the
    # loss and gain events
    loss_gain_index = np.column_stack([small_index_total, large_index_total])

    return loss_gain_index


def _interpolate_kernel(
    kernel: NDArray[np.float64],
    kernel_radius: NDArray[np.float64],
) -> RegularGridInterpolator:
    """Create a kernel interpolator that zeros out-of-bounds radii.

    Non-finite kernel entries are replaced with zeros, linear interpolation is
    used within the grid, and a zero ``fill_value`` prevents charge-blind
    extrapolation outside the tabulated radius range.

    Args:
        kernel: Two-dimensional coagulation kernel values.
        kernel_radius: Radii that define the kernel grid.

    Returns:
        RegularGridInterpolator that maps ``[r_small, r_large]`` pairs to
        kernel values with safe bounds handling.
    """
    grid = (kernel_radius, kernel_radius)
    cleaned_kernel = np.where(np.isfinite(kernel), kernel, 0.0)
    # Using linear interpolation inside domain; return zero for out-of-bound
    # points to avoid extrapolating charge-dependent values across bins.
    return RegularGridInterpolator(
        points=grid,
        values=cleaned_kernel,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )


def _calculate_probabilities(
    kernel_values: Union[float, NDArray[np.float64]],
    time_step: float,
    events: int,
    tests: int,
    volume: float,
    *,
    direct: bool = False,
) -> Union[float, NDArray[np.float64]]:
    """Calculate coagulation probabilities for sampled particle pairs.

    Args:
        kernel_values: Interpolated kernel values for particle pairs.
        time_step: Duration of the coagulation step in seconds.
        events: Number of possible collisions for the pair set.
        tests: Number of collision trials drawn for this pair set.
        volume: System volume in cubic meters.
        direct: Enforce the index callback's precomputed trial bound.

    Returns:
        Probability (or array of probabilities) that collisions occur during
        the step.
    """
    if direct:
        # Match the operation order used to round up the trial count.
        # Multiplying tests by volume first can round a unit probability up.
        probabilities = kernel_values * time_step * events / volume / tests
        if np.any(probabilities > 1):
            raise ValueError("direct kernel exceeded its sampling bound")
        return probabilities
    return kernel_values * time_step * events / (tests * volume)


def _final_coagulation_state(
    small_indices: NDArray[np.int64],
    large_indices: NDArray[np.int64],
    particle_radius: NDArray[np.float64],
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Resolve chained coagulation events to consistent merge pairs.

    When a particle appears as both a small and large partner, this function
    remaps merges so each small particle maps to one final large particle.

    Args:
        small_indices: Indices of smaller particles in candidate merges.
        large_indices: Indices of larger particles in candidate merges.
        particle_radius: Current particle radii used to order remapping.

    Returns:
        Tuple of ``(small_indices, large_indices)`` with conflicts resolved.
    """
    # Find common indices that appear in both small and large arrays
    commons, small_common, large_common = np.intersect1d(
        small_indices, large_indices, return_indices=True
    )
    if not commons.size:
        return small_indices, large_indices

    # A remap moves every occurrence of a destination together. Track those
    # groups by their original labels, preserving the radius-ordered updates.
    labels, groups = np.unique(large_indices, return_inverse=True)
    parents = list(range(len(labels)))

    def destination(group: int) -> int:
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    order = np.argsort(particle_radius[commons])
    sources = groups[large_common[order]].tolist()
    targets = groups[small_common[order]].tolist()
    for source, target in zip(sources, targets, strict=True):
        parents[source] = destination(target)

    resolved = np.fromiter(
        (destination(i) for i in range(len(labels))),
        dtype=np.intp,
        count=len(labels),
    )
    large_indices[:] = labels[resolved[groups]]
    return small_indices, large_indices
