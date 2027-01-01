"""Time-dependent profile forcing for moving air and fixed finite volumes."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

from particula.coupling.flows import DuneFlowStrategy, SoundingFlow, SpatialFlow
from particula.coupling.prescribed import DuneFlow
from particula.flow.fields import _points
from particula.flow.sounding import (
    SOUNDING_COLUMNS as SOUNDING_COLUMNS,
)
from particula.flow.sounding import (
    Sounding as Sounding,
)
from particula.flow.sounding import (
    SoundingSequence as SoundingSequence,
)


def _rounded_reversal(knot, other, wind, opposite):
    """Round a linear wind reversal once on the requested clock."""
    a, b, u, v = (
        Fraction(*value.as_integer_ratio())
        for value in (knot, other, wind, opposite)
    )
    root = a + (b - a) * u / (u - v)
    clock = type(knot)
    if not root:
        return clock(0)
    # Locate the binary exponent without rounding through float64. Round
    # the absolute tick index with ties to even, also for subnormal times.
    info = np.finfo(clock)
    exponent = root.numerator.bit_length() - root.denominator.bit_length()
    if abs(root) < Fraction(2) ** exponent:
        exponent -= 1
    shift = max(exponent, info.minexp) - info.nmant
    return np.ldexp(clock(round(root / Fraction(2) ** shift)), shift)


def _ratio_keys(pairs):
    """Identify equal ratios of nonzero wind magnitudes without rounding."""
    # Each float64 speed is an integer significand times a power of two.
    # Normalize the significand ratio to [1, 2) and reduce it exactly.
    # Dividing the speeds in float64 could merge distinct clock ticks.
    mantissa, exponent = np.frexp(np.abs(pairs))
    x, y = (mantissa.T * 2**53).astype(np.int64)
    shift = x < y
    x[shift] *= 2
    power = exponent[:, 0] - exponent[:, 1] - shift
    common = np.gcd(x, y)
    return np.column_stack((x // common, y // common, power))


def _distinct_ratios(pairs):
    """Keep one pair per exact ratio of opposite wind magnitudes."""
    if len(pairs) <= 1 or np.all(pairs == pairs[0]):
        return pairs[:1]
    keys = _ratio_keys(pairs)
    if np.all(keys == keys[0]):
        return pairs[:1]
    return pairs[np.unique(keys, axis=0, return_index=True)[1]]


def _interpolated_ratios(sequence, i, field, heights, segments):
    """Find distinct exact reversals among vertically interpolated winds."""

    def ratio(height):
        x = sequence._wind_at(i, field, height)
        y = sequence._wind_at(i + 1, field, height)
        return -x / y if x * y < 0 else None

    # On a common pair of linear segments, equal ratios at two distinct
    # heights certify proportionality throughout their overlap. Each group
    # is contiguous because the layer centers are sorted.
    ratios = set()
    breaks = np.flatnonzero(np.any(segments[1:] != segments[:-1], axis=1)) + 1
    for group in np.split(heights, breaks):
        first = ratio(group[0])
        ratios.add(first)
        if len(group) > 1:
            last = ratio(group[-1])
            ratios.add(last)
            if first is None or first != last:
                ratios.update(ratio(h) for h in group[1:-1])
    ratios.discard(None)
    return ratios


def _reversal_candidates(sequence, i, field, levels, a, b, boundary):
    """Find candidate crossings without losing small layer speeds."""
    indices = []
    winds = []
    measured = np.ones(len(levels), dtype=bool)
    uncertain = np.zeros(len(levels), dtype=bool)
    eps = np.finfo(float).eps
    tiny = np.finfo(float).tiny
    margin = 16 * eps
    subnormal = False
    for source in sequence._sources[i : i + 2]:
        z, wind = source[field]
        upper = np.searchsorted(z, levels).clip(1, len(z) - 1)
        lower = upper - 1
        indices.append(upper)
        interior = (levels != z[upper]) & (levels != z[lower])
        measured &= ~interior
        # Form the height fraction first. A tiny wind divided by the
        # source spacing can vanish even when the layer speed is nonzero.
        width = z[upper] - z[lower]
        low_weight = (z[upper] - levels) / width
        high_weight = (levels - z[lower]) / width
        bottom, top = wind[lower], wind[upper]
        low = bottom * low_weight
        high = top * high_weight
        values = low + high
        residual = np.abs(values)
        # A height weight or its product with a nonzero wind can vanish.
        # Recheck these interior levels even when both products look calm.
        uncertain |= (
            interior
            & ((bottom != 0) | (top != 0))
            & ((low_weight < tiny) | (high_weight < tiny) | (residual < tiny))
        )
        # Cancellation amplifies relative error in the sampled wind.
        # Widen the search proportionally. Bypass the screen entirely
        # for centers that may have lost half their significant bits.
        magnitude = np.maximum(np.abs(low), np.abs(high))
        uncertain |= (magnitude > 0) & (residual <= np.sqrt(eps) * magnitude)
        reduced = (residual < magnitude) & ~uncertain
        if np.any(reduced):
            loss = np.max(magnitude[reduced] / residual[reduced])
            margin = max(margin, 16 * eps * loss)
        winds.append(values)
        subnormal |= np.any((wind != 0) & (np.abs(wind) < tiny))
        subnormal |= np.any((residual > 0) & (residual < tiny))
    left, right = winds
    flip = ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))
    if subnormal:
        uncertain |= ~measured
    flip &= ~uncertain
    if np.any(flip) and not subnormal:
        # Scale by the larger speed and allow for rounding in the height
        # weights, wind ratio and time boundary. This only widens the search.
        u, v = np.abs(left[flip]), np.abs(right[flip])
        ratio = np.minimum(u, v) / np.maximum(u, v)
        fraction = np.where(u <= v, ratio, 1) / (1 + ratio)
        first = np.min(fraction[fraction > boundary + margin], initial=np.inf)
        flip[flip] = (fraction >= boundary - margin) & (
            fraction <= first + margin
        )
    direct = flip & measured
    pairs = np.column_stack((left[direct], right[direct]))
    roots = [_rounded_reversal(a, b, x, y) for x, y in _distinct_ratios(pairs)]
    between = (flip & ~measured) | uncertain
    if np.any(between):
        ratios = _interpolated_ratios(
            sequence,
            i,
            field,
            levels[between],
            np.column_stack(indices)[between],
        )
        roots.extend(_rounded_reversal(a, b, r, -1) for r in ratios)
    return np.array(roots, dtype=type(a))


@dataclass(frozen=True)
class ChangingSoundingFlow(SpatialFlow):
    """Interpolate atmospheric profiles over level ground or a fixed dune."""

    sequence: SoundingSequence
    terrain: tuple | None = None  # crest, Gaussian width, level lid, all m

    def __post_init__(self):
        """Check that the common profile spans the entire prescribed dune."""
        if not isinstance(self.sequence, SoundingSequence):
            raise TypeError("supply a SoundingSequence")
        if self.terrain is not None:
            self._provider(self.sequence.profiles[0])

    def _provider(self, profile):
        if self.terrain is None:
            return SoundingFlow(profile)
        return DuneFlowStrategy(DuneFlow(profile, *self.terrain))

    def sample(self, xyz, time, *, device="cpu"):
        """Sample world positions within the common profile coverage."""
        points = _points(xyz, time)
        levels = points[:, 2]
        if self.terrain is not None:
            dune = self._provider(self.sequence.profiles[0]).dune
            bed = dune.ground(points[:, 0])
            levels = (levels - bed) / (1 - bed / dune.lid)
        profile = self.sequence._at(time, levels)
        return self._provider(profile).sample(points, time, device=device)

    def reference_air(self, grid, coord, time, device):
        """Sample pointwise atmosphere on the fixed grid geometry."""
        profile = self.sequence._at(time, coord[:, 2])
        return self._provider(profile).reference_air(grid, coord, time, device)

    def parcel_trace(self, parcel_id, xyz, time, aerosol, *, provenance):
        """Integrate each linear time segment and retain the profile knots.

        Integrate the mean wind at the fixed streamline height, retaining
        the measured vertical segments through cancellation. Raise ValueError
        if a nonzero segment mean rounds to zero in float64.
        """
        from particula.coupling.prescribed import Track, make_parcel_trace

        time = np.asarray(time, dtype=float)
        if (
            time.ndim != 1
            or len(time) < 2
            or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)
        ):
            raise ValueError("supply increasing finite sample times")
        self.sequence.bracket(time[0])
        self.sequence.bracket(time[-1])
        knots = np.array(
            [
                time[0],
                *[s for s in self.sequence.times if time[0] < s < time[-1]],
                time[-1],
            ]
        )
        samples = np.union1d(time, knots)
        initial = np.asarray(xyz, dtype=float)
        if initial.shape != (3,) or not np.isfinite(initial).all():
            raise ValueError("give a finite world position")
        # The mapped coordinate eta is constant for an air center. Evaluating
        # above the analytical bed in eta also resolves near-surface tracks.
        if self.terrain is not None:
            dune = self._provider(self.sequence.profiles[0]).dune
            bed = dune.ground(initial[0])
            eta = (initial[2] - bed) / (1 - bed / dune.lid)
            if not 0 <= eta <= dune.lid:
                raise ValueError("initial position outside the dune layer")
        else:
            eta = initial[2]

        # Along a streamline J(x) dx/dt = U(eta,t). Integrating J once
        # separates terrain geometry from the time integral of the wind.
        self.sequence.profiles[0].thermodynamics(eta)
        means = self._parcel_wind(eta, samples)
        increments = means * np.diff(samples)[:, None]
        xy = initial[:2] + np.vstack(
            (np.zeros(2), np.cumsum(increments, axis=0))
        )
        z = np.full(len(xy), eta)
        if self.terrain is not None:
            width = dune.width * np.sqrt(2)
            amplitude = dune.height / dune.lid * dune.width * np.sqrt(np.pi / 2)

            def primitive(x):
                return x - amplitude * erf(x / width)

            targets = primitive(initial[0]) + xy[1:, 0] - initial[0]
            if amplitude > 0:
                xy[1:, 0] = [
                    brentq(
                        lambda x, goal=target: primitive(x) - goal,
                        np.nextafter(target - amplitude, -np.inf),
                        np.nextafter(target + amplitude, np.inf),
                    )
                    for target in targets
                ]
            bed = dune.ground(xy[:, 0])
            z = bed + (1 - bed / dune.lid) * eta
        track = Track(samples, np.column_stack((xy, z)), None)
        fields = np.array(
            [
                self.sequence._thermodynamics(t, h)
                for t, h in zip(samples, z, strict=True)
            ]
        )
        return track, make_parcel_trace(
            parcel_id,
            track,
            aerosol,
            "; ".join(
                (
                    provenance,
                    self.sequence.time_origin,
                    self.sequence.provenance,
                )
            ),
            *fields.T,
        )

    def _parcel_wind(self, eta, samples):
        """Integrate linear segments at a fixed height between sample times."""
        # A long track can have many samples per knot. Resolve its vertical
        # wind once per sounding and only revisit sensitive time averages.
        times = np.asarray(self.sequence.times)
        index = np.searchsorted(times, samples[:-1], side="right") - 1
        components = ("east", "north")
        knots = range(index[0], index[-1] + 2)
        exact = [
            [self.sequence._wind_at(i, field, eta) for field in components]
            for i in knots
        ]
        wind = np.asarray(exact, dtype=float)
        lost = (wind == 0) & np.asarray(exact, dtype=bool)
        offset = index - index[0]
        left = wind[offset]
        right = wind[offset + 1]
        a, b = times[index], times[index + 1]
        with np.errstate(over="ignore", invalid="ignore"):
            span = b - a
            # Half a subnormal duration can round to zero in seconds.
            w = (samples[:-1] - a) / span + (np.diff(samples) / span) / 2
            means, sensitive = self.sequence._blend_wind(
                left, right, w[:, None]
            )
        sensitive |= ~np.isfinite(span[:, None]) | ~np.isfinite(means)
        sensitive |= lost[offset] | lost[offset + 1]
        for j, axis in np.argwhere(sensitive):
            i = index[j]
            weight = self.sequence._exact_weight(i, samples[j : j + 2])
            means[j, axis] = self.sequence._mean_wind(
                i, components[axis], eta, weight
            )
        return means

    def interval(self, grid, start, end, mixing=None, *, device="cpu"):
        """Split at knots and face reversals before integrating linear flux.

        Reversal times use the precision of the requested seconds (at least
        float64). Rounding an interior reversal to a clock tick can affect
        the volume exchanged during a very short frame. If a reversal rounds
        onto a sounding knot in the accepted interval, raise ValueError.
        Use a local time origin or a wider clock to improve resolution.
        A finite frame can lie between knots whose difference overflows.
        In that case only the time fractions use scaled seconds.
        A nonzero layer mean wind that rounds to zero in the float64 profile
        raises ValueError before computing transfers.
        """
        i = self.sequence.bracket(start)
        self.sequence.bracket(end)
        if end <= start:
            raise ValueError("require increasing finite seconds")
        clock = np.result_type(start, end, np.float64).type
        a, b = map(clock, self.sequence.times[i : i + 2])
        # For flat and terrain-following grids the horizontal volume factors
        # are positive. The zero of a face rate is therefore the zero of its
        # upstream component at the layer center. Layer-normal flux is zero.
        levels = (grid.edges[2][:-1] + grid.edges[2][1:]) / 2
        stop = min(b, end)
        unresolved_end = False
        # Opposite finite knots can have an overflowing difference. Scale
        # only the time fractions, keeping exact crossings on the input clock.
        scale = self.sequence._time_scale(i)
        span = b * scale - a * scale
        scaled_start = clock(start) * scale
        before = scaled_start - a * scale
        # Keep crossings on the rounding boundary for exact evaluation.
        # At the first knot retain even those that round back onto it.
        boundary = -1.0
        if start > a:
            following = np.nextafter(clock(start), b)
            next_offset = following * scale - a * scale
            boundary = (before / span + next_offset / span) / 2
        z = self.sequence.profiles[i].height
        # Match the point sampler's 1e-10 m tolerance and edge values.
        if levels[0] < z[0] - 1e-10 or levels[-1] > z[-1] + 1e-10:
            raise ValueError("height outside sounding")
        levels = np.clip(levels, z[0], z[-1])
        for axis, field in enumerate(("east", "north")):
            sides = grid.boundaries[2 * axis : 2 * axis + 2]
            if grid.shape[axis] == 1 and all(
                mode in ("closed", "deposit") for mode in sides
            ):
                continue
            roots = _reversal_candidates(
                self.sequence, i, field, levels, a, b, boundary
            )
            if start == a and np.any(roots <= a):
                raise ValueError("clock cannot resolve wind reversal")
            unresolved_end |= np.any(roots >= b)
            stop = np.min(roots[roots > start], initial=stop)
        if stop == b and unresolved_end:
            raise ValueError("clock cannot resolve wind reversal")
        # A one-tick frame has no absolute midpoint on the caller's clock.
        # Measure from the nearer knot so the smaller interpolation weight
        # survives even when its complement rounds to one.
        scaled_stop = clock(stop) * scale
        after = b * scale - scaled_stop
        duration = scaled_stop - scaled_start
        # Normalize before halving to retain odd subnormal clock ticks.
        fraction = min(before, after) / span + (duration / span) / 2
        # Vertical cancellation can erase a donor even on a long frame.
        times = (clock(start), clock(stop))
        profile = self.sequence._interpolate(
            i, fraction, from_right=after < before, times=times, levels=levels
        )
        provider = self._provider(profile)
        return provider.interval(grid, start, stop, mixing, device=device)
