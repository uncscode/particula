"""Coagulation rate calculations for particle populations.

This module defines discrete and continuous ways (via summation or
integration) to compute the gain and loss terms in coagulation
processes. Each function isolates specific calculation details,
allowing for easier testing and flexibility in usage.

The discrete functions use a supplied kernel. See Norris (1999), Sections
1–2, for the pair balance and Shima et al. (2009), Appendix B, for the
continuous collision term.
"""

from typing import Union

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RectBivariateSpline  # type: ignore

from particula._citation_guard import native_real, seen_marks
from particula.dynamics.coagulation._optimized_cpu import (
    validate_algorithm_mode,
)
from particula.particles._population import radius_node_widths

_GAIN = "coagulation.discrete.gain.spline"
_CONTRACTION = "coagulation.discrete.loss.contraction"
_OUTER = "coagulation.discrete.loss.outer"
_PAIR_BATCH_SIZE = 32


def _record_rate(scope, concentration, kernel, result):
    """Admit only a nonempty finite result with one rate per bin."""
    from particula.citations._collection import mark

    if (
        native_real(concentration)
        and native_real(kernel)
        and type(result) is np.ndarray
        and native_real(result)
        and result.ndim == 1
        and result.size
        and np.shape(kernel) == (result.size, result.size)
        and (scope == _GAIN or np.size(concentration) == result.size)
        and np.isfinite(np.max(result))
        and np.isfinite(np.min(result))
    ):
        mark(scope)


def get_coagulation_loss_rate_discrete(
    concentration: Union[float, NDArray[np.float64]],
    kernel: NDArray[np.float64],
    *,
    algorithm_mode: str = "optimized",
) -> Union[float, NDArray[np.float64]]:
    """Calculate the coagulation loss rate via a discrete summation approach.

    For bin j return Lⱼ = Nⱼ Σᵢ Kᵢⱼ Nᵢ. Each self-collision removes two
    parents, so the removal rate has no factor of one half.
    If the reference product Nᵢ Nⱼ underflows or overflows, combine the
    binary exponents of all three factors before restoring the scale.

    Args:
        concentration: Number concentrations N per bin [m⁻³], shape (n,).
        kernel: Symmetric pair kernel K [m³/s], shape (n, n).
        algorithm_mode: Implementation mode: ``"optimized"`` (default, uses
            matrix-vector contraction without allocating an outer-product
            matrix) or ``"reference"`` (original outer-product summation).

    Returns:
        Loss magnitudes per bin [m⁻³ s⁻¹], shape (n,).

    Examples:
        ```py
        import numpy as np
        import particula as par

        conc = np.array([1.0, 2.0, 3.0])
        kern = np.ones((3, 3))
        loss = par.dynamics.get_coagulation_loss_rate_discrete(conc, kern)
        print(loss)
        # [ 6. 12. 18.]
        ```

    References:
        - Norris (1999), Section 1, discrete loss term, manuscript p. 2.
          https://arxiv.org/pdf/math/9801145#page=2
    """
    if seen_marks() is not None:
        from particula.citations._collection import _current, suppress

        if (frame := _current()) is not None:
            # Run the same function under a mask, including validation and
            # NumPy error handlers. The masked call goes straight to the sum.
            with suppress():
                result = _native_loss(
                    concentration, kernel, algorithm_mode=algorithm_mode
                )
            if type(algorithm_mode) is str and native_real(concentration):
                scope = (
                    _CONTRACTION
                    if algorithm_mode == "optimized"
                    and np.ndim(concentration) == 1
                    else _OUTER
                )
                if scope not in frame.uses:
                    _record_rate(scope, concentration, kernel, result)
            return result
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        conc_arr = np.asarray(concentration, dtype=np.float64)
        kern_arr = np.asarray(kernel, dtype=np.float64)
        if (
            conc_arr.ndim == 1
            and kern_arr.ndim == 2
            and kern_arr.shape == (conc_arr.size, conc_arr.size)
        ):
            return conc_arr * (conc_arr @ kern_arr)
    return np.sum(_weighted_pairs(concentration, concentration, kernel), axis=0)


def _weighted_pairs(left, right, kernel):
    """Return ordered collision rates Kᵢⱼ Nᵢ Nⱼ [m⁻³ s⁻¹]."""
    try:
        # Multiply concentrations first so empty partners contribute zero
        # even when the kernel times one occupied bin would overflow.
        with np.errstate(under="raise", over="raise"):
            pairs = np.outer(left, right)
    except FloatingPointError:
        # A tiny or huge intermediate can still give a representable rate.
        # Combine binary exponents before restoring the scale, retaining
        # the same outer-product ordering for reference loss and gain checks.
        first, second, weights = np.broadcast_arrays(
            np.ravel(left)[:, None], np.ravel(right), kernel
        )
        rates = np.empty(weights.shape, dtype=np.float64)
        for start in range(0, rates.shape[0], _PAIR_BATCH_SIZE):
            rows = slice(start, start + _PAIR_BATCH_SIZE)
            x = np.asarray(first[rows], dtype=np.float64)
            y = np.asarray(second[rows], dtype=np.float64)
            weight = np.asarray(weights[rows], dtype=np.float64)
            # Locate the affected pairs. Scaling an unrelated normal
            # product can round a subnormal weighted rate twice.
            with np.errstate(under="ignore", over="ignore"):
                product = x * y
            scale = np.isinf(product) | (
                (np.abs(product) < np.finfo(np.float64).tiny)
                & (x != 0)
                & (y != 0)
            )
            batch = rates[rows]
            np.multiply(product, weight, out=batch, where=~scale)
            batch[scale] = _scaled_pair_rates(x[scale], y[scale], weight[scale])
        return rates
    return kernel * pairs


def _scaled_pair_rates(left, right, weight):
    """Round exceptional pair rates at the float64 range limits."""
    x, x_exp = np.frexp(left)
    y, y_exp = np.frexp(right)
    k, k_exp = np.frexp(weight)
    fraction = x * y * k
    exponent = x_exp + y_exp + k_exp

    # Three nonzero fractions give a magnitude in [1/8, 1). Only the
    # following exponent windows can straddle a subnormal midpoint or
    # overflow. Allow for rounding in both multiplications.
    limits = np.finfo(np.float64)
    error = 2 * limits.eps
    unit_exp = limits.minexp - limits.nmant  # Smallest subnormal is 2^-1074.
    low = (exponent >= unit_exp) & (exponent < limits.minexp + 3)
    units = np.ldexp(np.abs(fraction[low]), exponent[low] - unit_exp)
    low[low] = np.abs(units % 1 - 0.5) <= error * units
    high = (exponent >= limits.maxexp) & (exponent <= limits.maxexp + 3)
    ratio = np.ldexp(np.abs(fraction[high]), exponent[high] - limits.maxexp)
    high[high] = np.abs(ratio - 1) <= error

    # Each binary64 fraction is an integer times 2^-53. Multiply those
    # integers exactly and round once, including any downward scaling in
    # the division. Leave upward scaling to ldexp for NumPy overflow handling.
    bits = limits.nmant + 1
    scale = 1 << bits
    for i in np.flatnonzero(low | high):
        product = int(x[i] * scale) * int(y[i] * scale) * int(k[i] * scale)
        shift = min(int(exponent[i]), 0)
        fraction[i] = product / (1 << (3 * bits - shift))
        exponent[i] -= shift
    return np.ldexp(fraction, exponent)


def get_coagulation_gain_rate_discrete(
    radius: Union[float, NDArray[np.float64]],
    concentration: Union[float, NDArray[np.float64]],
    kernel: NDArray[np.float64],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the coagulation gain rate (using a quasi-continuous approach).

    Convert per-bin number to density per radius using arithmetic midpoint
    edges bounded by the first and last nodes (trapezoidal weights).
    For product radius r and smaller parent x, the other
    radius is y = (r³ − x³)^(1/3). Integrate the nonnegative part of the
    cubic pair-density spline times r²/y² over r_min ≤ x ≤ r/∛2 using
    trapezoids refined on the input grid. Products at or below ∛2 times
    the first radius have zero gain. Restore the bin width afterward.
    The last bin samples births from the reconstructed density just
    inside the cutoff. Its parents are not point masses at the nodes.

    Args:
        radius: Increasing positive radius nodes [m], shape (n,), n ≥ 4.
        concentration: Number concentrations per bin [m⁻³], shape (n,).
        kernel: Symmetric pair kernel [m³/s], shape (n, n).

    Returns:
        Approximate births per bin [m⁻³ s⁻¹], shape (n,).

    Raises:
        ValueError: If fewer than four radius nodes are supplied, the
            number balance overflows, or integrated births exceed the
            total discrete parent loss.

    Examples:
        ```py
        import numpy as np
        import particula as par

        r = np.array([1e-7, 2e-7, 3e-7, 4e-7])
        conc = np.array([1.0, 0.5, 0.2, 0.1])
        kern = np.ones((4, 4)) * 1e-9

        gain_val = par.dynamics.get_coagulation_gain_rate_discrete(
            r, conc, kern
        )
        print(gain_val)
        ```

    References:
        - Norris (1999), Section 2, operator preceding Eq. (2.1).
          https://doi.org/10.1214/aoap/1029962598
        - Shima et al. (2009), Appendix B, collision term following
          Eq. (26). https://arxiv.org/pdf/physics/0701103
    """
    if seen_marks() is not None:
        from particula.citations._collection import _current, suppress

        if (frame := _current()) is not None:
            with suppress():
                result = _native_gain(radius, concentration, kernel)
            if _GAIN not in frame.uses and native_real(radius):
                _record_rate(_GAIN, concentration, kernel, result)
            return result
    if not isinstance(radius, np.ndarray):
        radius = np.asarray([radius])
    if not isinstance(concentration, np.ndarray):
        concentration = np.asarray([concentration])

    if radius.size < 4:
        raise ValueError("Cubic gain requires at least four radius nodes.")

    # Each interval contributes half its length to each adjacent node.
    # Difference first so close nodes cannot round to the same midpoint.
    spacing = np.diff(radius, prepend=radius[0], append=radius[-1])
    widths = 0.5 * (spacing[:-1] + spacing[1:])
    concentration_pdf = concentration / widths

    gain_pdf = _gain_per_radius(radius, concentration_pdf, kernel)
    try:
        with np.errstate(over="raise"):
            gain = gain_pdf * widths
    except FloatingPointError as exc:
        raise ValueError("Discrete number balance must be finite.") from exc
    _check_number_balance(gain, concentration, kernel, "Discrete")
    return gain


def _check_number_balance(
    gain: NDArray[np.float64],
    concentration: NDArray[np.float64],
    kernel: NDArray[np.float64],
    distribution: str,
) -> None:
    """Compare integrated births and ordered pair losses in m⁻³ s⁻¹."""
    # A steep jump across closely spaced nodes can make the cubic spline
    # overshoot. Each collision removes two parents and produces at most
    # one birth. Allow quadrature error, but never a net number source.
    if np.any(np.isnan(gain)):
        # Preserve the helper's nonfinite spline result for invalid inputs.
        return
    number = np.broadcast_to(
        np.ravel(np.asarray(concentration, dtype=np.float64)), gain.shape
    )
    weights = np.broadcast_to(kernel, (number.size, number.size))
    loss = 0.0
    try:
        with np.errstate(over="raise", invalid="raise"):
            for start in range(0, number.size, _PAIR_BATCH_SIZE):
                rows = slice(start, start + _PAIR_BATCH_SIZE)
                pairs = _weighted_pairs(
                    number[rows],
                    number,
                    np.asarray(weights[rows], dtype=np.float64),
                )
                loss += pairs.sum()
            births = gain.sum()
    except FloatingPointError as exc:
        raise ValueError(
            f"{distribution} number balance must be finite."
        ) from exc
    if births > loss:
        raise ValueError(
            f"{distribution} coagulation gain exceeds total loss and would "
            "increase particle number. Check the radius grid for "
            "compressed intervals and resolve sharp population changes."
        )


def _gain_per_radius(
    radius: NDArray[np.float64],
    concentration: NDArray[np.float64],
    kernel: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Integrate over represented parent pairs once, returning m⁻⁴ s⁻¹."""
    interp = RectBivariateSpline(
        x=radius, y=radius, z=kernel * np.outer(concentration, concentration)
    )

    # Equal parents set the upper limit for the smaller parent. A product
    # of two minimum-size parents has a zero-length integration interval.
    minimum = radius[0]
    equal_parent_ratio = 2 ** (1 / 3)
    threshold = minimum * equal_parent_ratio
    first = np.searchsorted(radius, threshold, side="right")
    gain = np.zeros_like(radius, dtype=np.float64)
    if first == radius.size:
        # Even finite inputs can overflow during fitting. Skipping evaluation
        # must not turn an invalid fit into a successful zero-rate observation.
        if not np.all(np.isfinite(interp.get_coeffs())):
            gain[:] = np.nan
        return gain

    # A uniform panel wider than the span of both neighboring intervals can
    # skip a parent peak. For each interval store the
    # shorter of the two adjacent spans, including just one at the ends.
    span = radius[2:] - radius[:-2]
    interval_span = np.minimum(np.r_[span[0], span], np.r_[span, span[-1]])
    # Batch products to bound the extra storage for the merged meshes.
    uniform = np.linspace(0, 1, radius.size)
    grid = radius - minimum
    batch_size = 32
    for start in range(first, radius.size, batch_size):
        rows = slice(start, start + batch_size)
        product = radius[rows, None]
        # Form offsets from the excess to retain a positive interval even
        # when dividing a product just above threshold rounds to minimum.
        length = (product - threshold) / equal_parent_ratio
        step = length / (radius.size - 1)
        offsets = length * uniform
        fine = interval_span < step
        if np.any(fine):
            # Replace uniform samples inside each fine run by its original
            # nodes. Keep both endpoints so interior nodes use exactly the
            # radius widths of the loss integral. Pad with zero-width panels.
            inside = np.searchsorted(grid, offsets[:, 1:-1], side="right")
            offsets[:, 1:-1] = np.where(
                interval_span[inside - 1] < step, length, offsets[:, 1:-1]
            )
            include = fine[:, :-1] | fine[:, 1:]
            native = np.where(include, grid[1:-1], length)
            offsets = np.concatenate(
                (offsets, np.minimum(native, length)), axis=1
            )
            offsets.sort(axis=1)
            # Do not evaluate the common trailing padding of this batch.
            last = np.max(np.count_nonzero(offsets < length, axis=1))
            offsets = offsets[:, : last + 1]

        smaller = minimum + offsets
        larger = np.cbrt(product**3 - smaller**3)
        # Project cubic undershoot in sparse tails, not the population update.
        pairs = np.maximum(interp.ev(smaller, larger), 0.0)
        gain[rows] = product[:, 0] ** 2 * np.trapezoid(
            pairs / larger**2, x=offsets, axis=1
        )
    return gain


# Retain the original bindings for masked evaluation even when a caller
# replaces a module attribute after importing a helper.
_native_gain = get_coagulation_gain_rate_discrete
_native_loss = get_coagulation_loss_rate_discrete


def get_coagulation_loss_rate_continuous(
    radius: Union[float, NDArray[np.float64]],
    concentration: Union[float, NDArray[np.float64]],
    kernel: NDArray[np.float64],
    *,
    algorithm_mode: str = "optimized",
) -> Union[float, NDArray[np.float64]]:
    """Calculate the coagulation loss rate via continuous integration.

    This method integrates the product of kernel and concentration over
    the radius grid. The equation is:

    - loss_rate(r) = concentration(r) × ∫ kernel(r, r') × concentration(r') dr'

    Args:
        radius: The particle radius array [m].
        concentration: The particle distribution.
        kernel: Coagulation kernel matrix (NDArray[np.float64]).
        algorithm_mode: Implementation mode: ``"optimized"`` (default, uses
            trapezoidal quadrature weights with matrix-vector contraction) or
            ``"reference"`` (original 2D trapezoid array evaluation).

    Returns:
        The coagulation loss rate.

    Examples:
        ```py
        import numpy as np
        import particula as par

        r = np.array([1e-7, 2e-7, 3e-7])
        conc = np.array([1.0, 0.5, 0.2])
        kern = np.ones((3, 3)) * 1e-9

        loss_cont = par.dynamics.get_coagulation_loss_rate_continuous(
            r, conc, kern
        )
        print(loss_cont)
        ```

    References:
        - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
          physics, Chapter 13, Equation 13.61.
    """
    mode = validate_algorithm_mode(algorithm_mode)
    if mode == "optimized":
        rad_arr = np.asarray(radius, dtype=np.float64)
        conc_arr = np.asarray(concentration, dtype=np.float64)
        kern_arr = np.asarray(kernel, dtype=np.float64)
        if (
            rad_arr.ndim == 1
            and conc_arr.ndim == 1
            and rad_arr.size == conc_arr.size
            and rad_arr.size >= 2
            and kern_arr.ndim == 2
            and kern_arr.shape == (rad_arr.size, rad_arr.size)
        ):
            dr = np.diff(rad_arr)
            weights = np.empty_like(rad_arr)
            weights[0] = 0.5 * dr[0]
            weights[-1] = 0.5 * dr[-1]
            if rad_arr.size > 2:
                weights[1:-1] = 0.5 * (dr[:-1] + dr[1:])
            return conc_arr * (kern_arr @ (conc_arr * weights))
    # concentration (n,) and kernel (n,n)
    # Cast result to handle numpy return type
    # Using type: ignore for np.trapezoid return type compatibility
    return concentration * np.trapezoid(y=kernel * concentration, x=radius)  # type: ignore[operator,return-value]


def get_coagulation_gain_rate_continuous(
    radius: Union[float, NDArray[np.float64]],
    concentration: Union[float, NDArray[np.float64]],
    kernel: NDArray[np.float64],
) -> Union[float, NDArray[np.float64]]:
    """Calculate the coagulation gain rate via continuous integration.

    For product radius r, integrate K(x, y) n(x) n(y) r²/y² over the
    smaller parent radius r_min ≤ x ≤ r/∛2, where y = (r³ − x³)^(1/3).
    Use input nodes where one uniform panel can skip both intervals
    adjacent to a parent node. The gain is zero when the integration
    interval is empty or has zero length. At the largest product radius
    the partner lies below the upper cutoff, so gain can be positive.

    A sharp change across a short radius interval can make the cubic
    spline overestimate births. With trapezoidal widths w and number
    densities N = w n, integrated births must not exceed the removal
    rate Nᵀ K N. This global check rules out a net number source. It
    does not enforce one birth per collision or mass conservation.
    Check both number and material under grid refinement.

    Args:
        radius: Increasing positive radius nodes [m], shape (n,), n ≥ 4.
        concentration: Number density per radius [m⁻⁴], shape (n,).
        kernel: Symmetric pair kernel [m³/s], shape (n, n).

    Returns:
        Approximate births per unit radius [m⁻⁴ s⁻¹], shape (n,).

    Raises:
        ValueError: If the number balance overflows or integrated births
            exceed total parent loss. A CPU coagulation substep rejects
            this proposal before updating any box.

    Examples:
        ```py
        import numpy as np
        import particula as par

        r = np.array([1e-7, 2e-7, 3e-7, 4e-7])
        conc = np.array([1.0, 0.5, 0.2, 0.1])
        kern = np.ones((4, 4)) * 1e-9

        gain_cont = par.dynamics.get_coagulation_gain_rate_continuous(
            r, conc, kern
        )
        print(gain_cont)
        ```

    References:
        - Seinfeld, J. H., & Pandis, S. N. (2016). Atmospheric chemistry and
          physics, Chapter 13, Equation 13.61.
    """
    grid = np.asarray(radius, dtype=np.float64)
    pdf = np.ravel(np.asarray(concentration, dtype=np.float64))
    gain = _gain_per_radius(grid, pdf, kernel)
    widths = radius_node_widths(grid)
    try:
        with np.errstate(over="raise"):
            births = gain * widths
            number = pdf * widths
    except FloatingPointError as exc:
        raise ValueError("Continuous number balance must be finite.") from exc
    _check_number_balance(births, number, kernel, "Continuous")
    return gain
