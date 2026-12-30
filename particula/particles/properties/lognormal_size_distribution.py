"""Lognormal size distribution properties."""

# pylint: disable=line-too-long

# from typing import Union
import numpy as np
from numpy.typing import NDArray

from particula.particles._distribution_citations import (
    array_query,
    record,
    record_array,
    staged_distribution,
)
from particula.util.validate_inputs import validate_inputs


@array_query("particle.distribution.lognormal.pdf")
@validate_inputs(
    {
        "x_values": "nonnegative",
        "mode": "positive",
        "geometric_standard_deviation": "positive",
        "number_of_particles": "positive",
    }
)
def get_lognormal_pdf_distribution(
    x_values: NDArray[np.float64],
    mode: NDArray[np.float64],
    geometric_standard_deviation: NDArray[np.float64],
    number_of_particles: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Compute the lognormal particle number per unit size (PDF).

    Each mode integrates to its full `number_of_particles` entry on
    `x_values`, even if the grid captures only a tail. To estimate the
    number below a size cut, use a grid that spans and resolves every
    mode and includes the cut as a grid point. Then integrate the
    returned density up to and including that point.

    For mode $i$, let $N_i$ be its requested number, $m_i$ its median
    and $s_i$ the natural log of its geometric standard deviation (GSD).
    The lognormal density for $x>0$ is

    $$
    f_i(x) = \frac{\exp[-\ln^2(x/m_i)/(2s_i^2)]}{x s_i \sqrt{2\pi}}.
    $$

    With $f_i(0)=0$ and $T_x$ the trapezoidal integral over `x_values`,
    the returned density at grid point $x_j$ is

    $$
    \mathrm{PDF}(x_j) = \sum_i N_i \frac{f_i(x_j)}{T_x(f_i)}.
    $$

    The density $f_i$ peaks below the median at $m_i\exp(-s_i^2)$.
    For a median of 1 µm and a GSD of 2, the peak is at 0.62 µm.

    Args:
        x_values: At least two strictly increasing nonnegative sizes (1D).
        mode: Positive median sizes (SciPy's `scale`) in the units of
            `x_values`.
        geometric_standard_deviation: GSD greater than one for each mode.
        number_of_particles: Positive number of particles per mode.

    Returns:
        Particles per unit size at each point in `x_values` (1D).

    Raises:
        ValueError: If a mode has zero or nonfinite area on the supplied
            grid, or the population cannot be represented.

    Examples:
        ```py title="Example"
        import numpy as np
        import particula as par
        x_vals = np.linspace(1e-9, 1e-6, 100)
        par.particles.get_lognormal_pdf_distribution(
            x_values=x_vals,
            mode=np.array([5e-8, 1e-7]),
            geometric_standard_deviation=np.array([1.5, 2.0]),
            number_of_particles=np.array([1e9, 5e9])
        )
        # Output: [...]
        ```

    References:
        - [Log-normal Distribution Wikipedia](https://en.wikipedia.org/wiki/Log-normal_distribution)
        - [Probability Density Function Wikipedia](https://en.wikipedia.org/wiki/Probability_density_function)
        - [Scipy Lognorm Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html)
    """
    return _lognormal_grid_distribution(
        x_values,
        mode,
        geometric_standard_deviation,
        number_of_particles,
        discrete=False,
    )


@array_query("particle.distribution.lognormal.pmf")
@validate_inputs(
    {
        "x_values": "nonnegative",
        "mode": "positive",
        "geometric_standard_deviation": "positive",
        "number_of_particles": "positive",
    }
)
def get_lognormal_pmf_distribution(
    x_values: NDArray[np.float64],
    mode: NDArray[np.float64],
    geometric_standard_deviation: NDArray[np.float64],
    number_of_particles: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Compute lognormal particle counts per size bin (PMF).

    Each mode's bin counts sum to its full `number_of_particles` entry
    on `x_values`, even if the grid captures only a tail. To estimate
    the number below a size cut, use a grid that spans and resolves every
    mode and includes the cut as a grid point. Then sum the bin counts
    where `x_values` is strictly below the cut.

    For mode $i$, let $N_i$ be its requested number and $f_i$ its
    lognormal density with median $m_i$ and SciPy shape parameter
    $s_i=\ln(\mathrm{GSD}_i)$, where GSD is the geometric standard
    deviation. For grid points $x_1,\ldots,x_n$, use forward
    widths $w_j=x_{j+1}-x_j$ for $j<n$ and extrapolate the last width
    as $w_n=w_{n-1}^2/w_{n-2}$. Each mode is normalized by the sum of
    its width-weighted densities over all bins.

    $$
    \mathrm{PMF}_j = \sum_i N_i
    \frac{f_i(x_j) w_j}{\sum_{k=1}^n f_i(x_k) w_k}.
    $$

    The density $f_i$ peaks below the median at $m_i\exp(-s_i^2)$.
    For a median of 1 µm and a GSD of 2, the peak is at 0.62 µm.

    Args:
        x_values: At least three strictly increasing nonnegative sizes (1D).
        mode: Positive median sizes (SciPy's `scale`) in the units of
            `x_values`.
        geometric_standard_deviation: GSD greater than one for each mode.
        number_of_particles: Positive number of particles per mode.

    Returns:
        Particle counts for the bins at each point in `x_values` (1D).

    Raises:
        ValueError: If a mode's density has zero or nonfinite trapezoidal
            area on the grid, or the population cannot be represented.

    Examples:
        ```py title="Example"
        import numpy as np
        import particula as par
        x_vals = np.linspace(1e-9, 1e-6, 100)
        par.particles.get_lognormal_pmf_distribution(
            x_values=x_vals,
            mode=np.array([5e-8, 1e-7]),
            geometric_standard_deviation=np.array([1.5, 2.0]),
            number_of_particles=np.array([1e9, 5e9])
        )
        # Output: [...]
        ```

    References:
        - [Log-normal Distribution Wikipedia](https://en.wikipedia.org/wiki/Log-normal_distribution)
        - [Probability Mass Function Wikipedia](https://en.wikipedia.org/wiki/Probability_mass_function)
        - [Scipy Lognorm Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html)
    """
    return _lognormal_grid_distribution(
        x_values,
        mode,
        geometric_standard_deviation,
        number_of_particles,
        discrete=True,
    )


def _check_modal_inventory(
    realized: np.float64 | NDArray[np.float64],
    requested: NDArray[np.float64],
    quantity: str,
) -> None:
    """Reject a lost mode before summing could hide its contribution."""
    lost = np.flatnonzero(~np.isclose(realized, requested, rtol=1e-12, atol=0))
    if lost.size:
        raise ValueError(
            f"Lognormal mode[{lost[0]}] {quantity} cannot be represented "
            "on this grid."
        )


def _lognormal_grid_distribution(
    x_values: NDArray[np.float64],
    mode: NDArray[np.float64],
    geometric_standard_deviation: NDArray[np.float64],
    number_of_particles: NDArray[np.float64],
    *,
    discrete: bool,
    volume: float | None = None,
) -> NDArray[np.float64]:
    """Normalize each column before mixing modes.

    When the factory supplies represented counts and an air volume in m³,
    also check each mode after conversion back to number density.
    """
    if not (
        x_values.ndim == 1
        and geometric_standard_deviation.shape
        == mode.shape
        == number_of_particles.shape
    ):
        raise ValueError(
            "The shapes of geometric_standard_deviation, "
            "mode, and number_of_particles must match."
        )

    x_values = np.asarray(x_values, dtype=np.float64)
    if x_values.size < (3 if discrete else 2) or np.any(np.diff(x_values) <= 0):
        raise ValueError(
            "Lognormal distributions require an increasing grid "
            "with at least three PMF nodes or two PDF nodes."
        )

    # Keep scipy.stats out of processes that never use a distribution.
    from scipy.stats import lognorm

    nodes = x_values[:, None]
    scales = mode.ravel()
    sigma = np.log(geometric_standard_deviation.ravel(), dtype=np.float64)
    # Check each result explicitly, including nonfinite values from extreme
    # scales and underflow in the tails.
    with np.errstate(
        under="ignore", over="ignore", invalid="ignore", divide="ignore"
    ):
        log_density = lognorm.logpdf(nodes, s=sigma, scale=scales)
        area = np.trapezoid(np.exp(log_density), x=nodes, axis=0)
        invalid = np.flatnonzero(~np.isfinite(area) | (area <= 0))
        if invalid.size:
            i = invalid[0]
            raise ValueError(
                f"Lognormal mode[{i}] (scale={scales[i]}) has no finite "
                "positive area on the supplied grid. Check the GSD and "
                "extend or refine the grid."
            )

        if discrete:
            # Match the PDF converter's forward widths. Extrapolate the
            # last width in log space so squaring a small step cannot
            # round away the last bin.
            log_widths = np.log(np.diff(x_values))
            last = 2 * log_widths[-1] - log_widths[-2]
            log_density += np.append(log_widths, last)[:, None]

        # A relative weight may underflow even when its final count fits.
        # Include the modal count before the final exponentiation.
        log_density -= log_density.max(axis=0)

        def inventory(
            values: NDArray[np.float64],
        ) -> np.float64 | NDArray[np.float64]:
            """Sum bins or integrate density along the grid axis."""
            if discrete:
                return values.sum(axis=0)
            return np.trapezoid(values, x=x_values, axis=0)

        total = inventory(np.exp(log_density))
        counts = np.asarray(number_of_particles, dtype=np.float64).ravel()
        contributions = np.exp(log_density + (np.log(counts) - np.log(total)))
        _check_modal_inventory(inventory(contributions), counts, "population")
        if volume is not None:
            # Conversion can round away a smaller mode even if its stored
            # counts are accurate and the total density looks correct.
            _check_modal_inventory(
                inventory(contributions / volume),
                counts / volume,
                "number density",
            )
        population = contributions.sum(axis=1)
        combined = inventory(population)
        if not np.isfinite(combined) or not np.isclose(
            combined, counts.sum(), rtol=1e-12, atol=0
        ):
            raise ValueError(
                "Lognormal population cannot be represented on this grid."
            )
    return population


@staged_distribution
@validate_inputs(
    {
        "mode": "positive",
        "geometric_standard_deviation": "positive",
        "number_of_particles": "positive",
        "number_of_samples": "positive",
    }
)
def get_lognormal_sample_distribution(
    mode: NDArray[np.float64],
    geometric_standard_deviation: NDArray[np.float64],
    number_of_particles: NDArray[np.float64],
    number_of_samples: int,
    upper_bound: float = np.inf,
    lower_bound: float = 0,
) -> NDArray[np.float64]:
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    """Generate random samples from a lognormal distribution for given modes.

    Each mode keeps its share of the sample even when bounds exclude most
    of that mode. Draws within a mode follow its lognormal law conditioned
    on `lower_bound < size <= upper_bound`. All sizes use the same units.

    After assigning the whole part of each mode's sample quota, the largest
    fractional remainders receive the remaining slots. Ties follow input
    order.

    Args:
        mode: Positive lognormal scales (medians), one per mode.
        geometric_standard_deviation: Dimensionless GSD above one per mode.
        number_of_particles: Positive relative particle counts per mode.
        number_of_samples: Total number of random samples to generate.
        upper_bound: Inclusive upper size limit, positive or infinity.
        lower_bound: Exclusive lower size limit. Nonpositive values leave
            the lower tail unrestricted.

    Returns:
        Array of shape `(number_of_samples,)` in input mode order.

    Raises:
        ValueError: If the bounds admit no positive finite size, the interval
            cannot be resolved in log space, a GSD is at most one, or the
            modal counts have no finite positive total. Also raised if a
            mode has no positive draws or a bounded draw overflows.

    Examples:
        ```py title="Example"
        import numpy as np
        import particula as par
        par.particles.get_lognormal_sample_distribution(
            mode=np.array([5e-8, 1e-7]),
            geometric_standard_deviation=np.array([1.5, 2.0]),
            number_of_particles=np.array([1e9, 5e9]),
            number_of_samples=10_000
        )
        # Output: [...]
        ```

    References:
        - [Log-normal Distribution Wikipedia](https://en.wikipedia.org/wiki/Log-normal_distribution)
        - [Probability Density Function Wikipedia](https://en.wikipedia.org/wiki/Probability_density_function)
        - [Scipy Lognorm Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html)
    """
    lower_bound = float(lower_bound)
    upper_bound = float(upper_bound)
    if not (
        lower_bound < upper_bound
        and upper_bound > 0
        and lower_bound < np.finfo(float).max
    ):
        raise ValueError(
            "The interval (lower_bound, upper_bound] must contain a "
            "positive finite size."
        )

    # Allocate whole slots, then give the remaining slots to the modes
    # closest to their next whole slot. This preserves the sample budget.
    with np.errstate(over="ignore"):
        total = number_of_particles.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            "The total particle count must be finite and positive."
        )
    weights = number_of_particles / total
    quotas = number_of_samples * weights
    sample_counts = np.floor(quotas).astype(int)
    remaining = number_of_samples - int(sample_counts.sum())
    if remaining > 0:
        remainders = quotas - sample_counts
        order = np.argsort(-remainders, kind="stable")
        sample_counts[order[:remaining]] += 1

    if lower_bound <= 0 and upper_bound == np.inf:
        sizes = _sample_unbounded_modes(
            mode, geometric_standard_deviation, number_of_samples, sample_counts
        )
        record_array(sizes, "particle.distribution.lognormal.sample")
        return sizes

    # In log space each mode is normal with its own standardized limits.
    scales = np.broadcast_to(np.asarray(mode, dtype=float), sample_counts.shape)
    widths = np.log(
        np.broadcast_to(geometric_standard_deviation, sample_counts.shape),
        dtype=float,
    )
    if np.any(widths <= 0):
        raise ValueError("geometric_standard_deviation must exceed one.")
    minimum = np.nextafter(max(0.0, lower_bound), np.inf)
    if minimum == upper_bound:
        return np.full(number_of_samples, upper_bound, dtype=np.float64)

    log_lower = np.log(lower_bound) if lower_bound > 0 else -np.inf
    log_upper = np.log(upper_bound)
    active = sample_counts > 0
    if np.isfinite(log_lower) and np.isfinite(log_upper):
        # A few rounding steps in log space can dominate a narrow interval,
        # even when the transformed endpoints remain distinct. Require seven
        # bits of separation relative to the scales used in standardization.
        log_scale = max(
            abs(log_lower),
            abs(log_upper),
            np.max(np.abs(np.log(scales[active]))),
            np.max(widths[active]),
        )
        if log_upper - log_lower <= 128 * np.finfo(float).eps * log_scale:
            raise ValueError(
                "lower_bound and upper_bound are too close to sample "
                "reliably in standardized log space."
            )

    with np.errstate(over="ignore"):
        sizes = np.concatenate(
            [
                _sample_bounded_mode(
                    scales[i],
                    widths[i],
                    lower_bound,
                    upper_bound,
                    sample_counts[i],
                )
                for i in np.flatnonzero(active)
            ]
        )
    # Roundoff can hit the excluded lower endpoint or overshoot a finite
    # upper endpoint, including overflow just above the largest float.
    np.clip(sizes, minimum, upper_bound, out=sizes)
    if not np.all(np.isfinite(sizes)):
        raise ValueError("A bounded size exceeds the finite float64 range.")
    return sizes


def _log_ratio(value: float, scale: float) -> float:
    """Avoid both cancellation near the scale and overflow far from it."""
    if value <= 0:
        return -np.inf
    if abs(value - scale) < 0.5 * scale:
        return np.log1p((value - scale) / scale)
    return np.log(value) - np.log(scale)


def _sample_bounded_mode(
    scale: float,
    width: float,
    lower_bound: float,
    upper_bound: float,
    count: int,
) -> NDArray[np.float64]:
    """Draw offsets from the median or the nearest end of a distant tail."""
    from scipy.stats import truncnorm

    a = _log_ratio(lower_bound, scale) / width
    b = _log_ratio(upper_bound, scale) / width
    tail = max(a, -b)
    if tail < 8 and b - a >= 0.1:
        reference = scale
        offset = width * truncnorm.rvs(a, b, size=count)
        record("particle.distribution.lognormal.truncnorm")
    else:
        from_lower = a >= -b
        reference = lower_bound if from_lower else upper_bound
        span = (
            _log_ratio(upper_bound, lower_bound) / width
            if lower_bound > 0
            else np.inf
        )
        distance = _sample_normal_offsets(tail, span, count)
        record("particle.distribution.lognormal.bounded")
        offset = distance * (width if from_lower else -width)

    # Preserve offsets smaller than one rounding step in log(reference).
    sizes = np.exp(np.log(reference) + offset)
    near = np.abs(offset) < 0.5
    sizes[near] = reference + reference * np.expm1(offset[near])
    return sizes


def _sample_normal_offsets(
    tail: float, span: float, count: int
) -> NDArray[np.float64]:
    """Draw inward distances from the endpoint nearest the normal mean."""
    # In distant tails and narrow intervals, inverse-normal rounding can
    # exceed the spread of the draws. Work in distance y from the cutoff.
    distance = np.empty(count)
    pending = np.arange(count)
    while pending.size:
        uniform = np.random.random(pending.size)
        if tail >= 8:
            # The density factors as exp(-tail*y) exp(-y²/2). Propose
            # from the truncated exponential and accept with the second
            # factor. Beyond eight sigma, acceptance exceeds 98%.
            mass = -np.expm1(-tail * span)
            y = -np.log1p(-mass * uniform) / tail
            probability = np.exp(-0.5 * y**2)
        else:
            # For spans below 0.1 sigma a uniform proposal is efficient.
            # Normalize by the peak density, at zero if the cut straddles it.
            y = span * uniform
            peak = max(tail, 0.0)
            probability = np.exp(0.5 * (peak**2 - (tail + y) ** 2))
        accept = np.random.random(pending.size) < probability
        distance[pending[accept]] = y[accept]
        pending = pending[~accept]

    return distance


def _sample_unbounded_modes(
    mode: NDArray[np.float64],
    geometric_standard_deviation: NDArray[np.float64],
    number_of_samples: int,
    sample_counts: NDArray[np.int_],
) -> NDArray[np.float64]:
    """Preserve the seeded draw matrix used for resolved initialization."""
    from scipy.stats import lognorm

    distribution = lognorm.rvs(
        s=np.log(geometric_standard_deviation),
        scale=mode,
        size=(number_of_samples, sample_counts.size),
    )
    # A draw can underflow to zero at subnormal scales. Retain positive
    # replacements without borrowing sizes from a different mode.
    for i in np.flatnonzero(sample_counts):
        column = distribution[:, i]
        zeros = column == 0
        if np.any(zeros):
            if np.all(zeros):
                raise ValueError(f"No positive draws for mode {i}.")
            column[zeros] = np.random.choice(column[~zeros], zeros.sum())
    return np.concatenate(
        [distribution[:count, i] for i, count in enumerate(sample_counts)]
    )
