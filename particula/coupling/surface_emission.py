"""Finite-bed dust emission under a prescribed piecewise-linear wind."""

import hashlib
import json
from bisect import bisect_left
from dataclasses import asdict, dataclass
from fractions import Fraction
from inspect import getattr_static
from itertools import pairwise
from math import fsum, isfinite, isqrt, nextafter, prod, sqrt, ulp

import numpy as np

from particula._citation_guard import seen_marks
from particula.coupling._citations import selected, staged
from particula.coupling.flow_replay import GridReplay, _encode_time
from particula.dynamics.parcel_motion import Particle

_MASS_UNIT = Fraction(ulp(0.0))
_MIN_NORMAL = float(np.finfo(float).tiny)


def _shear_scalar(value, name):
    """Keep finite scalar inputs without NumPy integer wraparound."""
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"supply a real scalar {name}")
    if isinstance(value, (np.integer, np.float16, np.float32)):
        value = value.item()
    # Integer inputs need to fit the diagnostic's floating range.
    if isinstance(value, int):
        if abs(value) > int(np.finfo(float).max):
            raise ValueError(f"{name} outside float64 range")
    elif not np.isfinite(value):
        raise ValueError(f"supply a finite {name}")
    return value


def _shear_key(value):
    """Keep JSON numbers where exact and avoid extended scalar padding."""
    if isinstance(value, (int, float)):
        return value
    exact = _binary_fraction(value)
    rounded = float(value)
    if exact == rounded:
        return rounded
    # Hex also handles denominators beyond the decimal digit limit.
    return hex(exact.numerator), hex(exact.denominator)


@dataclass(frozen=True)
class DustClass:
    """Properties of an emitted dry spherical class in SI units.

    threshold is friction velocity (m/s), coefficient is kg/m²/s above
    normalized excess shear, diameter is m, density is kg/m³, slip is
    prescribed downward terminal speed (m/s), fractions are dry mass fractions.
    With patch motion enabled, all classes share the sand's stopping threshold.
    """

    name: str
    threshold: float | np.integer | np.floating
    coefficient: float
    diameter: float
    density: float
    fractions: tuple
    slip: float = 0.0

    def __post_init__(self):
        """Validate the dry mass and material partition."""
        object.__setattr__(self, "fractions", tuple(self.fractions))
        object.__setattr__(
            self, "threshold", _shear_scalar(self.threshold, "dust threshold")
        )
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not np.isfinite(
                [
                    self.coefficient,
                    self.diameter,
                    self.density,
                    self.slip,
                    *self.fractions,
                ]
            ).all()
            or min(self.threshold, self.diameter, self.density) <= 0
            or min(self.coefficient, self.slip, *self.fractions) < 0
            or not np.isclose(sum(self.fractions), 1.0, rtol=0.0, atol=1e-14)
        ):
            raise ValueError("invalid emitted dust class")

    @property
    def mass(self):
        """Return kg per physical grain of the emitted diameter."""
        return self.density * np.pi / 6 * self.diameter**3


@dataclass(frozen=True)
class BedPatch:
    """A bottom cell's erodible slope area (m²) and initial kg per class.

    Set start_threshold to the sand's starting friction velocity (m/s)
    to share motion across dust classes. Between stop and start the patch
    begins at rest unless initially_moving is True. Omit start_threshold
    to use independent class thresholds without memory. The start retains
    its supplied precision if conversion to float would change its value.
    Python integers and Fractions must convert without overflow. A finite
    NumPy floating scalar can use the full range of its own dtype.
    """

    name: str
    cell: int
    area: float
    available: tuple
    start_threshold: float | np.integer | np.floating | Fraction | None = None
    initially_moving: bool = False

    def __post_init__(self):
        """Check patch identity, physical surface area and inventory."""
        object.__setattr__(self, "available", tuple(self.available))
        if not isinstance(self.initially_moving, (bool, np.bool_)):
            raise ValueError("initially_moving must be boolean")
        object.__setattr__(
            self, "initially_moving", bool(self.initially_moving)
        )
        if self.initially_moving and self.start_threshold is None:
            raise ValueError("initially_moving requires a start threshold")
        if self.start_threshold is not None:
            start = self.start_threshold
            if isinstance(start, Fraction):
                # Fraction can retain NumPy integers that wrap on squaring.
                start = Fraction(int(start.numerator), int(start.denominator))
            elif type(start) is not int:
                start = _shear_scalar(start, "start threshold")
            if start <= 0:
                raise ValueError("supply a positive finite start threshold")
            # Integers and fractions just above float64 max can still
            # round to it. Keep the old float key only for exact casts.
            try:
                rounded = float(start)
            except OverflowError as exc:
                raise ValueError(
                    "start threshold outside float64 range"
                ) from exc
            if _binary_fraction(start) == rounded:
                start = rounded
            object.__setattr__(self, "start_threshold", start)
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or type(self.cell) is not int
            or self.cell < 0
            or not self.available
            or not np.isfinite([self.area, *self.available]).all()
            or self.area <= 0
            or min(self.available) < 0
        ):
            raise ValueError("invalid bed patch")

    def _configuration(self):
        """Keep existing replay signatures for memoryless patches."""
        config = asdict(self)
        if self.start_threshold is None:
            del config["start_threshold"], config["initially_moving"]
        else:
            config["start_threshold"] = _shear_key(self.start_threshold)
        return config


def _memoryless_integral(left, right, threshold, drag):
    """Check range where the wind dtype and shear factors meet."""
    # Doubled drag or squared threshold can exceed the wind dtype
    # even when the original scalar is finite.
    try:
        return _excess_integral(left, right, threshold, drag)
    except OverflowError as exc:
        raise ValueError(
            "memoryless shear overflows for this wind, drag and threshold"
        ) from exc


def _excess_integral(u0, u1, threshold, cd):
    """Integrate positive normalized excess shear over unit linear-wind time."""
    if u0.dtype.kind == "f" and u0.dtype.itemsize < 8:
        limits = np.finfo(u0.dtype)
        tiny, largest = float(limits.tiny), float(limits.max)
        try:
            # NumPy can silently round Python scalars to zero or subnormals
            # before arithmetic. Compare in Python precision, including 2*cd
            # in the linear term, and use the same fallback as for overflow.
            if not (
                (cd == 0 or tiny <= cd <= largest / 2)
                and tiny <= threshold**2 <= largest
            ):
                raise FloatingPointError("shear factors outside normal range")
            with np.errstate(all="raise"):
                terms = _shear_quadratic(u0, u1, threshold, cd, tiny=tiny)
                try:
                    excess = _integrate_shear(terms)
                except FloatingPointError:
                    # A tiny correction at a crossing can underflow even
                    # when the integral is normal. Keep its usual rounding.
                    with np.errstate(under="ignore"):
                        excess = _integrate_shear(terms)
                    if excess < tiny:
                        raise
                return excess / threshold**2
        except FloatingPointError:
            # Retry from the original components, including normalization.
            u0, u1 = u0.astype(np.float64), u1.astype(np.float64)
            # Each float32 component squares exactly in float64. Allow for
            # rounding the sum, scaling by drag and squaring the threshold,
            # including a change of spacing at a power of two.
            threshold_sq = threshold**2
            margin = 4 * ulp(threshold_sq)
            # These comparisons can lose range at an endpoint unused by
            # the integral. Keep the caller's policy for the flux itself.
            with np.errstate(under="ignore", over="ignore"):
                near_contact = (
                    abs(cd * (u0 @ u0) - threshold_sq) <= margin
                    or abs(cd * (u1 @ u1) - threshold_sq) <= margin
                )
            if near_contact:
                # The margin only selects the exact calculation. Equal
                # start and stop thresholds give the memoryless law.
                left = tuple(map(_binary_fraction, u0))
                right = tuple(map(_binary_fraction, u1))
                level = _binary_fraction(threshold) ** 2
                drag = _binary_fraction(cd)
                moving = drag * sum(v * v for v in left) > level
                return _motion_step(left, right, level, level, drag, moving)[0]
    return (
        _integrate_shear(_shear_quadratic(u0, u1, threshold, cd)) / threshold**2
    )


def _shear_quadratic(u0, u1, threshold, cd, *, tiny=None):
    """Return excess shear coefficients and the crossing discriminant."""
    d = u1 - u0
    dd, ud, uu = d @ d, u0 @ d, u0 @ u0
    # A dot product can lose a component without signaling underflow.
    # Check before drag rescales it. Keep genuine zero norms and exactly
    # perpendicular changes on the original arithmetic path.
    if tiny is not None and (
        (dd < tiny and d.any())
        or (uu < tiny and u0.any())
        or (
            abs(ud) < tiny
            and dd
            and uu
            # Even float64 subtraction can change whether the dot is zero.
            and sum(
                x * (y - x)
                for x, y in zip(
                    map(_binary_fraction, u0),
                    map(_binary_fraction, u1),
                    strict=True,
                )
            )
        )
    ):
        raise FloatingPointError("wind dot product outside normal range")
    a, b, c = cd * dd, 2 * cd * ud, cd * uu - threshold**2
    return a, b, c, b * b - 4 * a * c


def _integrate_shear(terms):
    """Integrate positive shear before dividing by the squared threshold."""
    a, b, c, disc = terms
    cuts = [0.0, 1.0]
    if a and disc <= 0:
        # Convex shear stays positive except possibly at one tangent point.
        return max(0.0, c + b / 2 + a / 3)
    if a:
        q = -0.5 * (b + np.copysign(np.sqrt(disc), b))
        cuts += [r for r in (q / a, c / q) if 0 < r < 1]
    cuts.sort()
    result = 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        mid = (lo + hi) / 2
        if (a * mid + b) * mid + c > 0:
            # A quadratic's exact mean equals midpoint value + curvature term.
            result += (hi - lo) * (
                (a * mid + b) * mid + c + a * (hi - lo) ** 2 / 12
            )
    return result


def _binary_fraction(value):
    """Preserve the supplied binary scalar without narrowing it."""
    if isinstance(value, (np.integer, np.bool_)):
        return Fraction(int(value))
    return Fraction(*value.as_integer_ratio())


def _debit(stock, area, coefficient, duration, integral):
    """Subtract the segment demand in kg, capped by the available stock."""
    if not integral:
        return stock
    if isinstance(integral, Fraction):
        # A motion integral can lie outside float64 while its kg fit.
        scale = prod(map(_binary_fraction, (area, coefficient, duration)))
        return max(0, stock - scale * integral)
    if integral == np.inf:
        return 0
    try:
        # Keep ordinary products on the accepted clock. Python scalar
        # multiplication can lose range without signaling a NumPy error.
        with np.errstate(over="raise", under="raise"):
            scale = area * coefficient
            if not np.finfo(float).tiny <= scale < np.inf:
                raise FloatingPointError
            demand = _binary_fraction(scale * duration * integral)
    except (FloatingPointError, OverflowError):
        # Even an overflowing scale can fund only a partial withdrawal.
        factors = (area, coefficient, duration, integral)
        demand = prod(map(_binary_fraction, factors))
    return max(0, stock - demand)


def _frame_balance(stock):
    """Round only fractions of the smallest float64 kg, ties to the bed."""
    # Ordinary binary demands are already whole units. A range retry
    # can leave a denominator with factors other than two.
    if (
        stock.denominator <= _MASS_UNIT.denominator
        and stock.denominator.bit_count() == 1
    ):
        return stock
    units, remainder = divmod(stock, _MASS_UNIT)
    return (units + (2 * remainder >= _MASS_UNIT)) * _MASS_UNIT


def _surface_sum(values):
    """Sum a float64 surface lane, resolving intermediate overflow exactly."""
    try:
        return fsum(values)
    except OverflowError:
        # A partial in fsum can round up to infinity while the exact total
        # is still below the overflow midpoint.
        return float(sum(map(Fraction, values)))


def _emitted_prefixes(emitted):
    """Round each cumulative release once, independently of later frames."""
    prefixes = np.zeros((len(emitted) + 1, *emitted.shape[1:]))
    # Every stored release is an integer multiple of 2**-1074 kg. Shift
    # its binary numerator to this common scale without rounding the sum.
    scale = _MASS_UNIT.denominator
    bits = scale.bit_length()
    for p, j in np.ndindex(emitted.shape[1:]):
        units = 0
        rounded = 0.0
        for i, kg in enumerate(emitted[:, p, j], 1):
            if kg:
                numerator, denominator = kg.as_integer_ratio()
                units += numerator << (bits - denominator.bit_length())
                rounded = units / scale
            prefixes[i, p, j] = rounded
    prefixes.setflags(write=False)
    return prefixes


def _cell_totals(cells, kg, pooled):
    """Combine only cells where direct material delivery would fail."""
    keep = ~np.isin(cells, pooled)
    totals = [_surface_sum(kg[cells == cell]) for cell in pooled]
    return np.concatenate((cells[keep], pooled)), np.concatenate(
        (kg[keep], totals)
    )


def _check_drift(errors):
    """Bound each material after all contributions at a boundary."""
    if any(abs(error) > _MASS_UNIT / 2 for error in errors.values()):
        raise ValueError("cannot represent surface material partition")


def _check_partition(kg, dust, resolved, drift, *, pooled=None):
    """Carry coarse rounding of material shares across releases."""
    kg = kg[:, None]
    fractions = np.asarray(dust.fractions)
    count = kg / dust.mass
    material = count * (dust.mass * fractions) if resolved else kg * fractions
    # Only subnormal counts can lose significant precision in division.
    # Multiplying normal counts back by grain mass can itself overflow.
    small = count < np.finfo(float).tiny
    if (
        np.any(count == 0)
        or not np.allclose(
            count[small] * dust.mass, kg[small], rtol=1e-14, atol=0
        )
        or np.any((fractions > 0) & (material / count == 0))
    ):
        raise ValueError("cannot represent surface material partition")

    # Dividing a subnormal trace by kg can hide a large error.
    mass, mass_exp = np.frexp(kg)
    share, share_exp = np.frexp(fractions)
    scaled = np.ldexp(material, -mass_exp - share_exp)
    coarse = ~np.isclose(scaled, mass * share, rtol=1e-14, atol=0)
    if pooled is not None:
        # Delivery uses the rounded cell mass, but its error is relative
        # to the exact sum of all original patch releases.
        targets = [pooled * _binary_fraction(f) for f in fractions]
        coarse[0] = [
            abs(_binary_fraction(value) - target) > Fraction(1e-14) * target
            for value, target in zip(material[0], targets, strict=True)
        ]
    # A nearest subnormal split may close exactly in kg yet miss the
    # relative tolerance. Allow half a minimum unit per material across
    # the entire sequence, never a new allowance on every frame.
    drift = drift.copy()
    for i in np.flatnonzero(coarse.any(axis=1)):
        amount = kg[i, 0]
        # Keep exact closure for subnormal releases. An ordinary row can
        # differ by normal product rounding even with a valid trace.
        tolerance = 0 if amount < np.finfo(float).tiny else 1e-14 * amount
        if abs(_surface_sum(material[i]) - amount) > tolerance:
            raise ValueError("cannot represent surface material partition")
        for j in np.flatnonzero(coarse[i]):
            target = (
                targets[j]
                if pooled is not None
                else _binary_fraction(amount) * _binary_fraction(fractions[j])
            )
            actual = material[i, j]
            drift[j] = drift.get(j, 0) + _binary_fraction(actual) - target
            if actual != float(target):
                raise ValueError("cannot represent surface material partition")
    _check_drift(drift)
    return drift


def _small_payloads(kg, dust):
    """Flag positive releases with a possible subnormal conversion."""
    # A positive release can round to zero in a material lane, in its
    # count, or in a single grain. Check only affected frames.
    tiny = float(np.finfo(float).tiny)
    grain = float(dust.mass)
    limit = tiny / min(float(f) for f in dust.fractions if f > 0)
    return (kg > 0) & ((kg < max(limit, tiny * grain)) | (grain < limit))


def _partition_frames(kg, dust, cells, resolved):
    """Try direct delivery first, then combine only failing cell bins."""
    small = _small_payloads(kg, dust)
    grouped = {}
    if not small.any():
        return grouped
    # Resolved records retain patch identity. A bin combines only the
    # patches in one cell. Neither may borrow another lane's allowance.
    lanes = np.arange(len(cells)) if resolved else cells
    local = {}
    overall = {}
    for i in np.flatnonzero(small.any(axis=1)):
        pooled = []
        for lane in np.unique(lanes[small[i]]):
            here = lanes == lane
            previous = local.get(lane, {})
            try:
                current = _check_partition(
                    kg[i, here & small[i]], dust, resolved, previous
                )
            except ValueError:
                if resolved:
                    raise
                contributions = kg[i, here]
                current = _check_partition(
                    np.array([_surface_sum(contributions)]),
                    dust,
                    False,
                    previous,
                    pooled=sum(map(Fraction, contributions)),
                )
                pooled.append(lane)
            local[lane] = current
            for j, error in current.items():
                overall[j] = overall.get(j, 0) + error - previous.get(j, 0)
        # Check the class after the complete frame, never an arbitrary
        # ordering of simultaneous contributions from different lanes.
        _check_drift(overall)
        if pooled:
            grouped[i] = tuple(pooled)
    return grouped


def _limit_frame_totals(releases, stock, closing):
    """Keep both exact and sequential sums finite near float64 overflow."""
    largest = float(np.finfo(float).max)
    # The midpoint above the largest finite float rounds to infinity.
    overflow = Fraction(largest) + Fraction(ulp(largest)) / 2
    total = Fraction(0)
    running = 0.0
    for i, value in enumerate(releases):
        kg = float(value)
        room = overflow - max(total, Fraction(running))
        if kg >= room:
            if i != closing:
                raise ValueError("cannot represent finite surface releases")
            # Earlier rounded releases fix the unissued stock. A second
            # limit comes from adding the tail to the sequential prefix.
            available = Fraction(stock) - total
            room = (
                Fraction(stock) + Fraction(ulp(stock)) / 2 - Fraction(running)
            )
            kg = float(min(available, room))
            if kg >= room or kg > available:
                kg = nextafter(kg, 0.0)
            # Sequential rounding can leave less room than the exact
            # balance. Bound the deficit at both the stock and tail scales.
            tolerance = min(i * ulp(stock) / 2, 1e-14 * kg)
            if kg <= 0 or available - Fraction(kg) > tolerance:
                raise ValueError("cannot represent finite surface releases")
            releases[i] = kg
        total += Fraction(kg)
        running += kg


def _check_ceiling(kg, bed, dust, resolved):
    """Check one active patch and class near the float64 ceiling."""
    stock = bed[0]
    last = np.flatnonzero(kg)[-1]
    closing = last if bed[last + 1] == 0 else None
    _limit_frame_totals(kg, stock, closing)
    _surface_sum(kg)
    count = kg / dust.mass
    for fraction in dust.fractions:
        material = count * (dust.mass * fraction) if resolved else kg * fraction
        try:
            material.cumsum()
            if resolved:
                # Initial pending mass also has to fit in a checkpoint.
                _surface_sum(material)
        except (FloatingPointError, OverflowError):
            # A single material can round up through count × grain mass.
            # Try only the adjacent lower closing release, never a prefix.
            if not resolved or closing is None or dust.fractions != (1.0,):
                raise
            kg[last] = nextafter(kg[last], 0.0)
            payload = kg / dust.mass * dust.mass
            if (
                not kg[last]
                or sum(map(Fraction, kg)) > stock
                or _surface_sum(kg) != stock
                or kg.cumsum()[-1] != stock
                or _surface_sum(payload) != stock
                or payload.cumsum()[-1] != stock
            ):
                raise


def _check_counts(kg, grain, forcing, cells, grouped):
    """Check binned counts known to coexist before outward transport."""
    occupied = np.unique(cells)
    outward = forcing.grid.neighbors[occupied] != occupied[:, None]
    held = np.zeros(len(occupied))
    for i, frame in enumerate(forcing.frames):
        destinations, amounts = cells, kg[i]
        if i in grouped:
            destinations, amounts = _cell_totals(cells, amounts, grouped[i])
        increment = np.zeros_like(held)
        np.add.at(
            increment, np.searchsorted(occupied, destinations), amounts / grain
        )
        held += increment
        # A periodic face returning to the same cell frees no capacity.
        # GridRun checks the actual state after intercell or open transport.
        moving = (frame.transfer[occupied] > 0) | (frame.mixing[occupied] > 0)
        held[(moving & outward).any(axis=1)] = 0


def _linear_winds(knots, records, wind, p):
    """Interpolate the original binary inputs without rounding contacts."""
    i = 0
    for time in knots:
        while time > records[i + 1]:
            i += 1
        if time == records[i] or time == records[i + 1]:
            row = wind[i if time == records[i] else i + 1][p]
            yield tuple(map(_binary_fraction, row))
        else:
            a, b = map(_binary_fraction, records[i : i + 2])
            weight = (_binary_fraction(time) - a) / (b - a)
            yield tuple(
                (1 - weight) * _binary_fraction(u)
                + weight * _binary_fraction(v)
                for u, v in zip(wind[i][p], wind[i + 1][p], strict=True)
            )


def _motion_integral(value):
    """Keep the normal float rounding or carry the ratio to the kg debit."""
    try:
        rounded = float(value)
    except OverflowError:
        return value
    return rounded if rounded >= _MIN_NORMAL else value


def _to_crossing(a, b, c, level, stop_sq, preserve_range):
    """Integrate from above a level to the first contact on unit time.

    The squared speed is a t² + 2 b t + c, with b < 0. For the smaller
    root r, use r = (c - level) / (-b + sqrt(discriminant)). Eliminate
    a r² with the root equation to integrate without cancellation.
    """
    excess = c - level
    disc = b * b - a * excess
    ratio = disc / (b * b)
    factor = 1 / (1 + sqrt(ratio))
    try:
        r = float(excess / -b) * factor
        mean = float(excess / stop_sq) * (2 - factor) / 3
        integral = r * (mean + float((level - stop_sq) / stop_sq))
        if not preserve_range or (
            r >= _MIN_NORMAL and _MIN_NORMAL <= integral < np.inf
        ):
            return integral
    except OverflowError:
        if not preserve_range:
            raise

    # A very short leg can still carry a finite release. Recover rational
    # roots exactly. For an irrational root the original floating factor
    # stays between 1/2 and 1, regardless of the crossing time's scale.
    root = Fraction(isqrt(ratio.numerator), isqrt(ratio.denominator))
    weight = 1 / (1 + root) if root * root == ratio else Fraction(factor)
    duration = excess / -b * weight
    mean = (excess * (2 - weight) / 3 + level - stop_sq) / stop_sq
    return _motion_integral(duration * mean)


def _motion_step(left, right, low, high, drag, moving, *, preserve_range=False):
    """Return normalized release and end state, resting at stop equality.

    Keep squared speeds and contact decisions exact for the supplied
    binary data. Rounding a near miss to contact can alter all later
    intervals. Only the integrated flux needs floating point roots.
    """
    x, y = left
    u, v = right
    dx, dy = u - x, v - y
    a = drag * (dx * dx + dy * dy)
    b = drag * (x * dx + y * dy)
    c = drag * (x * x + y * y)
    end = a + 2 * b + c
    total = 0.0
    if moving:
        # Convex shear reaches the stop at an endpoint or on the way
        # to an interior minimum (including a single tangent point).
        touches = -a < b < 0 and b * b >= a * (c - low)
        if end > low and not touches:
            value = (a / 3 + b + c - low) / low
            return (
                _motion_integral(value) if preserve_range else float(value)
            ), True
        total = _to_crossing(a, b, c, low, low, preserve_range)
    if end > high:
        # Integrate the rising leg backward from the final wind.
        rise = _to_crossing(a, -(a + b), end, high, low, preserve_range)
        if preserve_range and (
            isinstance(total, Fraction)
            or isinstance(rise, Fraction)
            or not isfinite(total + rise)
        ):
            total = Fraction(total) + Fraction(rise)
        else:
            total += rise
    return total, end > low and end >= high


def _motion_schedule(
    knots, records, samples, starts, p, stop, start, initially_moving, drag
):
    """Yield the initial state, then mean excess and state at each knot."""
    low, high = stop**2, start**2
    winds = _linear_winds(knots, records, samples, p)
    left = next(winds)
    speed_sq = drag * sum(v * v for v in left)
    moving = speed_sq > low and (initially_moving or speed_sq >= high)
    # Only distinct thresholds leave a band in which history matters.
    if seen_marks() is not None and high > low:
        selected("coupling.emission.hysteresis")
    yield 0.0, moving
    for k, right in enumerate(winds):
        if records is knots and knots[k] in starts:
            # Without bracketing soundings, the next frame can supply a
            # differently rounded point sample. Carry motion in the band.
            left = tuple(map(_binary_fraction, starts[knots[k]][p]))
            speed_sq = drag * sum(v * v for v in left)
            moving = speed_sq > low and (moving or speed_sq >= high)
        integral, moving = _motion_step(
            left, right, low, high, drag, moving, preserve_range=True
        )
        yield integral, moving
        left = right


def _horizontal_speed(wind):
    """Return diagnostic wind speeds without losing narrow squared norms."""
    if wind.dtype.kind != "f" or wind.dtype.itemsize >= 8:
        return np.linalg.norm(wind, axis=1)
    # Preserve ordinary rounding. Only redo a patch in float64 when the
    # sum of squares overflows or reaches the subnormal range.
    with np.errstate(over="ignore", under="ignore"):
        speed = np.linalg.norm(wind, axis=1)
    retry = ~np.isfinite(speed) | (speed <= np.sqrt(np.finfo(wind.dtype).tiny))
    if np.any(retry):
        speed = speed.astype(np.float64)
        speed[retry] = np.linalg.norm(wind[retry].astype(np.float64), axis=1)
    return speed


def _wind_segments(forcing, knots, wind, starts):
    """Use a common wind dtype and clock within each accepted frame."""
    k = 0
    for i, frame in enumerate(forcing.frames):
        first = k
        while knots[k] < frame.end:
            k += 1
        # A provider may return a different dtype at each endpoint.
        # Include the starting side of a shared time in this frame only.
        rows = np.array(
            [starts.get(frame.start, wind[first]), *wind[first + 1 : k + 1]]
        )
        start = frame.start
        for j, (left, right) in enumerate(pairwise(rows), first + 1):
            end = knots[j]
            clock = np.result_type(frame.start, frame.end, start, end)
            duration = np.subtract(end, start, dtype=clock)
            yield i, j == k, duration, left, right
            start = end


def _complete_schedule(source):
    """A custom constructor can still reject a finished base schedule."""
    if getattr_static(type(source), "__init__") is not SurfaceEmission.__init__:
        return False
    return all(
        type(a) is np.ndarray and a.dtype.kind in "fiu" and np.isfinite(a).all()
        for a in (source.emitted, source.remaining, source.friction_velocity)
    )


class SurfaceEmission:
    """Prescribed bed exchange integrated over accepted replay intervals.

    Each interval's integrated release enters at its left endpoint. Refining
    accepted intervals refines the resulting transport timing. Forcing and
    emission have independent outputs and share the same fixed grid and clock.
    The bed balance for each patch and class retains every computed debit
    across wind segments. For demands finer than the smallest positive
    float64 mass, each boundary balance rounds to the nearest multiple of
    that unit, with ties kept on the bed. The frame releases the difference
    between those balances. Both outputs are stored as float64 kg.

    Near underflow, binned mode keeps separate patch contributions when
    they pass the local checks. If they fail, it pools the releases for
    that cell and class in that frame and retries the material split.
    It then checks accumulated rounding error across the whole class.
    If that check fails, it rejects the schedule without regrouping cells
    that passed locally, even if another grouping could work. Each resolved
    slot must carry its own material shares.

    At the float64 ceiling, only the release that empties the bed can be
    reduced to avoid overflow. If the partition or a positive closing
    release cannot be represented, schedule construction fails before
    record allocation.

    For patches with a start threshold, moving[boundary, patch] records
    sand motion at accepted replay times. Other columns are False, and
    moving is None when all patches use the memoryless law. Contact
    decisions compare squared speeds using the supplied wind components,
    dimensionless drag coefficient and thresholds without narrowing them.
    A very short crossing can still release measurable mass. If a
    crossing duration or motion integral loses float64 range, the
    schedule retries with ratios and keeps out-of-range integrals
    through conversion to kg. Irrational roots still use a rounded
    factor. The rounded friction_velocity diagnostic can hide a near miss.
    It reports the preceding frame's end sample at a shared time. A frame
    starting at a different precision samples its own wind there. If the
    squared speed overflows or underflows in float16 or float32, the
    diagnostic uses float64 for that patch.

    For custom float16 or float32 winds, the memoryless flux calculation
    retries in float64 when a shear factor or intermediate loses range.
    If a retry places an endpoint near threshold, it checks contact using
    the original binary values. Small drag coefficients and changing
    float16 winds can trigger frequent retries. Changed releases can
    require more resolved slots and invalidate older checkpoints.
    If an integer shear coefficient cannot be converted for a memoryless
    patch, construction raises ValueError for the entire schedule.

    Construct the schedule inside `citations.collect()` to record the
    emission law, even for a gust that releases zero mass. A later grid
    run uses the stored releases without evaluating the law again.
    Collection covers the native constructor and subclasses inheriting it.
    """

    @staged(accept_owner=_complete_schedule)
    def __init__(
        self,
        forcing,
        flow,
        patches,
        classes,
        materials,
        *,
        drag_coefficient,
        reference_height,
        ejection_height,
        representation,
        capacity=None,
        device="cpu",
    ):
        """Sample wind above the bed, integrate gusts and reserve record slots.

        reference_height and ejection_height are physical metres above bed.
        Supply dimensionless drag and the dust class threshold (the stop
        speed for sand motion) as integer or floating-point scalars. The
        patch start speed also accepts a Python Fraction. Arrays and
        booleans are invalid for all three inputs.
        capacity limits all resolved source records across the recording.
        Per-class rates use piecewise linear horizontal winds between knots.
        """
        if not isinstance(forcing, GridReplay):
            raise TypeError(
                "surface emission needs a recorded forcing schedule"
            )
        grid = forcing.grid
        self.patches, self.classes = tuple(patches), tuple(classes)
        self.materials = tuple(materials)
        for labels in (
            [p.name for p in self.patches],
            [d.name for d in self.classes],
            self.materials,
        ):
            if (
                not labels
                or len(set(labels)) != len(labels)
                or any(not isinstance(s, str) or not s.strip() for s in labels)
            ):
                raise ValueError(
                    "supply unique named patches, classes and materials"
                )
        drag_coefficient = _shear_scalar(drag_coefficient, "drag coefficient")
        if (
            representation not in ("binned", "resolved")
            or not np.isfinite([reference_height, ejection_height]).all()
            or drag_coefficient < 0
            or min(reference_height, ejection_height) <= 0
            or any(len(p.available) != len(self.classes) for p in self.patches)
            or any(
                len(d.fractions) != len(self.materials) for d in self.classes
            )
            or (
                capacity is not None
                and (type(capacity) is not int or capacity < 0)
            )
        ):
            raise ValueError("invalid surface emission configuration")
        self.representation = representation
        self.forcing_id = forcing.identity
        ref = self._reference_points(grid, ejection_height, reference_height)
        self._sample_and_integrate(
            forcing, flow, grid, ref, device, drag_coefficient
        )
        self.records = (
            np.argwhere(self.emitted > 0)
            if representation == "resolved"
            else np.empty((0, 3), dtype=int)
        )
        if capacity is not None and len(self.records) > capacity:
            raise ValueError("insufficient resolved surface record capacity")
        config = [
            self.forcing_id,
            representation,
            list(self.materials),
            [p._configuration() for p in self.patches],
            [
                {**asdict(d), "threshold": _shear_key(d.threshold)}
                for d in self.classes
            ],
            _shear_key(drag_coefficient),
            reference_height,
            ejection_height,
        ]
        digest = hashlib.sha256(
            json.dumps(config, sort_keys=True, allow_nan=False).encode()
        )
        if self._grouped:
            # Pooling changes delivery even for identical patch releases.
            digest.update(json.dumps(self._grouped, default=int).encode())
        if self.moving is not None:
            digest.update(self.moving.tobytes())
            self.moving.setflags(write=False)
        for a in (
            self.emitted,
            self.remaining,
            self.positions,
            self.cells,
            self.wind_times,
            self.friction_velocity,
            self.records,
        ):
            if a.dtype.itemsize > 8:
                # Extended times and friction speeds may have padding bytes.
                values = [
                    _encode_time(t) if np.isfinite(t) else str(t)
                    for t in a.flat
                ]
                digest.update(json.dumps(values).encode())
            else:
                digest.update(a.tobytes())
            a.setflags(write=False)
        self.identity = digest.hexdigest()

    def _reference_points(self, grid, ejection_height, reference_height):
        self.cells = np.array([p.cell for p in self.patches], dtype=int)
        if np.any(self.cells >= len(grid.centers)) or np.any(
            self.cells % grid.shape[2]
        ):
            raise ValueError("bed patches must occupy bottom cells")
        area = np.bincount(
            self.cells,
            weights=[p.area for p in self.patches],
            minlength=len(grid.volume),
        )
        face_area = np.linalg.norm(grid.face_geometry(4)[1], axis=1)
        if np.any(area > face_area * (1 + 1e-14)):
            raise ValueError("erodible area exceeds physical bed face area")
        ref = grid.coordinates[self.cells].copy()
        jac = grid.jacobian(ref[:, 0])
        if np.any(ejection_height >= jac * grid.spacing[2]) or np.any(
            reference_height > jac * (grid.bounds[2][1] - grid.bounds[2][0])
        ):
            raise ValueError(
                "ejection must be inside the bottom cell; sample below the lid"
            )
        ref[:, 2] = grid.bounds[2][0] + ejection_height / jac
        self.positions = grid.world(ref)
        ref[:, 2] = grid.bounds[2][0] + reference_height / jac
        return ref

    def _sample_and_integrate(self, forcing, flow, grid, ref, device, cd):
        # A shared array would let a later wide endpoint promote earlier
        # wind interpolation and bed debits. Keep accepted scalars at ties.
        knots = [forcing.frames[0].start, *(f.end for f in forcing.frames)]
        records = knots
        sequence = getattr(flow, "sequence", None)
        if sequence is not None:
            times = np.asarray(sequence.times)
            interior = times[(times > knots[0]) & (times < knots[-1])]
            knots = sorted(dict.fromkeys([*knots, *interior]))
            records = knots
            if any(p.start_threshold is not None for p in self.patches):
                # A partial replay still belongs to the original linear
                # segment. Keep both bracketing soundings for motion.
                first = max(
                    0, np.searchsorted(times, knots[0], side="right") - 1
                )
                last = np.searchsorted(times, knots[-1])
                records = times[first : last + 1]
        samples = {}

        def sample(time):
            # A bracketing sounding and a replay boundary can coincide
            # numerically but give different winds on their own clocks.
            key = (time, time.dtype)
            if key not in samples:
                row = flow.reference_air(grid, ref, time, device)[:, :2]
                if not np.isfinite(row).all():
                    raise ValueError("patch winds must be finite")
                samples[key] = row.copy()
            return samples[key]

        wind = [sample(t) for t in knots]
        original = wind if records is knots else [sample(t) for t in records]
        # A shared boundary can have distinct end and start clocks. Keep
        # one diagnostic per time, but sample both sides for integration.
        starts = {
            frame.start: sample(frame.start)
            for prev, frame in pairwise(forcing.frames)
            if prev.end.dtype != frame.start.dtype
        }
        self.wind_times = np.array(knots)
        # Only the diagnostic needs a floating square root. Integers
        # beyond uint64 would otherwise select NumPy object arithmetic.
        root_cd = np.sqrt(float(cd) if isinstance(cd, int) else cd)
        self.friction_velocity = np.array(
            [root_cd * _horizontal_speed(row) for row in wind]
        )
        schedules = self._motion_schedules(knots, records, original, starts, cd)
        segments = _wind_segments(forcing, knots, wind, starts)
        self._integrate(forcing, segments, schedules, cd)

    def _motion_schedules(
        self, knots, records, samples, starts, drag_coefficient
    ):
        schedules = {}
        if not any(p.start_threshold is not None for p in self.patches):
            return schedules
        # Compare ratios even for validation. NumPy can round an integer
        # to the other operand's floating dtype before testing equality.
        stops = [_binary_fraction(d.threshold) for d in self.classes]
        stop = stops[0]
        common = all(other == stop for other in stops[1:])
        drag = _binary_fraction(drag_coefficient)
        for p, patch in enumerate(self.patches):
            if patch.start_threshold is None:
                continue
            start = _binary_fraction(patch.start_threshold)
            if start < stop or not common:
                raise ValueError(
                    "sand motion requires a common class threshold "
                    "at or below the patch start threshold"
                )
            schedules[p] = _motion_schedule(
                knots,
                records,
                samples,
                starts,
                p,
                stop,
                start,
                patch.initially_moving,
                drag,
            )
        return schedules

    def _integrate(self, forcing, segments, schedules, drag_coefficient):
        initial = np.array([p.available for p in self.patches], dtype=float)
        self.remaining = np.empty((len(forcing.times), *initial.shape))
        self.remaining[0] = initial
        self.emitted = np.empty((len(forcing.frames), *initial.shape))
        # A withdrawal can be smaller than one spacing of the stock or
        # the frame total. Never feed a rounded diagnostic back into either.
        mass = np.array(
            [[_binary_fraction(kg) for kg in row] for row in initial],
            dtype=object,
        )
        frame_start = mass.copy()
        frame_balance = np.frompyfunc(_frame_balance, 1, 1)
        motion = np.array(
            [
                next(schedules[p])[1] if p in schedules else False
                for p in range(len(self.patches))
            ],
            dtype=bool,
        )
        self.moving = None
        if schedules:
            self.moving = np.empty(
                (len(forcing.times), len(motion)), dtype=bool
            )
            self.moving[0] = motion
        for i, final, duration, left, right in segments:
            for p, patch in enumerate(self.patches):
                if patch.start_threshold is not None:
                    integral, motion[p] = next(schedules[p])
                for j, dust in enumerate(self.classes):
                    if not mass[p, j] or not dust.coefficient:
                        continue
                    if patch.start_threshold is None:
                        integral = _memoryless_integral(
                            left[p],
                            right[p],
                            dust.threshold,
                            drag_coefficient,
                        )
                    mass[p, j] = _debit(
                        mass[p, j],
                        patch.area,
                        dust.coefficient,
                        duration,
                        integral,
                    )
            if final:
                # Share one boundary between adjacent releases. Rounding
                # each subnormal release separately can create or lose kg.
                closing = frame_balance(mass)
                self.emitted[i] = frame_start - closing
                self.remaining[i + 1] = closing
                frame_start = closing
                if self.moving is not None:
                    self.moving[i + 1] = motion

        self._check_delivery(initial, forcing)
        self._cumulative = _emitted_prefixes(self.emitted)

        # Capacity and identity checks can still reject this schedule.
        selected("coupling.emission.excess")

    def _check_delivery(self, initial, forcing):
        """Check both float64 limits before allocating slots."""
        largest = float(np.finfo(float).max)
        # A release and its addition can each round up by half a spacing.
        margin = len(self.emitted) * ulp(largest)
        grouped = []
        grains = np.ones(len(self.classes))
        # If even the largest count times the number of slots fits with
        # room for rounding, no count reduction can approach overflow.
        safe_count = largest / 2 / self.emitted.size
        check_pending = False
        resolved = self.representation == "resolved"
        try:
            with np.errstate(
                over="raise", divide="raise", invalid="raise", under="ignore"
            ):
                for j, dust in enumerate(self.classes):
                    kg = self.emitted[:, :, j]
                    if not kg.any():
                        continue
                    grain = float(dust.mass)
                    # Accepted fractions may exceed one by the class
                    # normalization tolerance. Include that in both limits.
                    scale = float(max(1.0, *dust.fractions))
                    if not 0 < grain <= largest / scale or not isfinite(
                        kg.max() / grain
                    ):
                        raise ValueError(
                            "cannot represent finite surface releases"
                        )
                    for p in np.flatnonzero(
                        initial[:, j] >= (largest - margin) / scale
                    ):
                        if kg[:, p].any():
                            _check_ceiling(
                                kg[:, p],
                                self.remaining[:, p, j],
                                dust,
                                resolved,
                            )

                    pooled = _partition_frames(kg, dust, self.cells, resolved)
                    grouped.extend((i, j, ids) for i, ids in pooled.items())
                    grains[j] = grain
                    if kg.max() / grain >= safe_count:
                        if resolved:
                            check_pending = True
                        else:
                            _check_counts(
                                kg, grain, forcing, self.cells, pooled
                            )

                if check_pending:
                    # Every future slot shares the same pending count lane,
                    # across all patches and classes, in record order.
                    counts = (self.emitted / grains).ravel()
                    _surface_sum(counts)
                    counts.cumsum()
        except (OverflowError, FloatingPointError) as exc:
            raise ValueError(
                "cannot represent finite surface releases"
            ) from exc
        # Freeze just the pooled entries in a copyable, searchable sequence.
        self._grouped = tuple(sorted(grouped))

    def bind(self, forcing, layout):
        """Check compatibility and construct stable weighted resolved slots."""
        from particula.coupling.grid_run import Release

        if forcing.identity != self.forcing_id or (
            layout.materials and layout.materials != self.materials
        ):
            raise ValueError("surface forcing or material order mismatch")
        if self.representation == "binned" and not {
            d.name for d in self.classes
        }.issubset(layout.bins):
            raise ValueError("missing surface size class in grid bins")
        releases = []
        for i, p, j in self.records:
            d = self.classes[j]
            grain = Particle(
                id=f"surface/{i}/{p}/{j}",
                cell=str(self.cells[p]),
                position=tuple(self.positions[p]),
                radius=d.diameter / 2,
                density=d.density,
                count=self.emitted[i, p, j] / d.mass,
                masses=tuple(d.mass * np.asarray(d.fractions)),
                charge=0.0,
            )
            releases.append(Release(grain, d.slip, int(i)))
        return tuple(releases)

    def field_increment(self, index, layout, n):
        """Convert emitted kg to count and dry-material lanes."""
        a = np.zeros((n, layout.width))
        ng, nb, nm = len(layout.gases), len(layout.bins), len(layout.materials)
        for j, d in enumerate(self.classes):
            b = layout.bins.index(d.name)
            kg = self.emitted[index, :, j]
            if not kg.any():
                continue
            cells = self.cells
            if self._grouped:
                key = (index, j)
                k = bisect_left(self._grouped, key)
                if k < len(self._grouped) and self._grouped[k][:2] == key:
                    cells, kg = _cell_totals(cells, kg, self._grouped[k][2])
            np.add.at(a[:, ng + b], cells, kg / d.mass)
            start = ng + nb + b * nm
            np.add.at(
                a[:, start : start + nm], cells, kg[:, None] * d.fractions
            )
        return a
