"""Time-dependent profile forcing for moving air and fixed finite volumes."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

from particula.coupling.flows import DuneFlowStrategy, SoundingFlow, SpatialFlow
from particula.coupling.prescribed import DuneFlow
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


def _distinct_ratios(pairs):
    """Keep one pair per exact ratio of opposite wind magnitudes."""
    if len(pairs) <= 1 or np.all(pairs == pairs[0]):
        return pairs[:1]
    # Each float64 speed is an integer significand times a power of two.
    # Normalize the significand ratio to [1, 2) and reduce it exactly.
    # Dividing the speeds in float64 could merge distinct clock ticks.
    mantissa, exponent = np.frexp(np.abs(pairs))
    x, y = (mantissa.T * 2**53).astype(np.int64)
    shift = x < y
    x[shift] *= 2
    power = exponent[:, 0] - exponent[:, 1] - shift
    common = np.gcd(x, y)
    keys = np.column_stack((x // common, y // common, power))
    if np.all(keys == keys[0]):
        return pairs[:1]
    return pairs[np.unique(keys, axis=0, return_index=True)[1]]


def _reversal_candidates(a, b, boundary, left, right):
    """Round only crossings that can determine the next accepted time."""
    # Order crossings by fraction of the knot interval. Dividing by the
    # larger speed first keeps the normalized sum between one and two.
    u, v = np.abs(left), np.abs(right)
    ratio = np.minimum(u, v) / np.maximum(u, v)
    fraction = np.where(u <= v, ratio, 1) / (1 + ratio)

    # The fraction uses a ratio, sum and division. The boundary averages
    # two ratios of time differences. Allow eight float64 epsilons for
    # their combined rounding in [0, 1]. This only widens the search.
    margin = 8 * np.finfo(float).eps
    first = np.min(fraction[fraction > boundary + margin], initial=np.inf)
    keep = (fraction >= boundary - margin) & (fraction <= first + margin)
    pairs = _distinct_ratios(np.column_stack((left[keep], right[keep])))
    return np.array(
        [_rounded_reversal(a, b, x, y) for x, y in pairs], dtype=type(a)
    )


def _short_frame_profile(profile, profiles, levels, times):
    """Retain the mean wind in layers near a reversal on a short frame."""
    a, b, start, stop = (Fraction(*t.as_integer_ratio()) for t in times)
    # For linear wind the mean equals the value at the exact midpoint.
    # Use the same layer winds as the root search. Rounding the mean at
    # profile knots before vertical interpolation can also erase it.
    weight = (start + stop - 2 * a) / (2 * (b - a))
    z = profile.height
    # Insert every covered center so correcting one layer cannot change
    # the interpolated wind in its neighbors. Keep the original coverage.
    heights = np.union1d(z, levels[(levels >= z[0]) & (levels <= z[-1])])
    wind = {}
    for field in ("east", "north"):
        left, right = (
            np.interp(heights, p.height, getattr(p, field)) for p in profiles
        )
        mean = left * float(1 - weight) + right * float(weight)
        mean[left == right] = left[left == right]
        scale = np.maximum(np.abs(left), np.abs(right))
        small = np.abs(mean) <= 2 * np.sqrt(np.finfo(float).eps) * scale
        for j in np.flatnonzero(small & (left != right)):
            u = Fraction(*left[j].as_integer_ratio())
            v = Fraction(*right[j].as_integer_ratio())
            mean[j] = float(u + (v - u) * weight)
        wind[field] = mean
    return Sounding(
        heights, *profile.thermodynamics(heights), wind["east"], wind["north"]
    )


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
        return self._provider(self.sequence.at(time)).sample(
            xyz, time, device=device
        )

    def reference_air(self, grid, coord, time, device):
        """Sample pointwise atmosphere on the fixed grid geometry."""
        return self._provider(self.sequence.at(time)).reference_air(
            grid, coord, time, device
        )

    def parcel_trace(self, parcel_id, xyz, time, aerosol, *, provenance):
        """Integrate each linear time segment and retain the profile knots."""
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
        wind = np.array(
            [
                [np.interp(eta, p.height, field) for field in (p.east, p.north)]
                for p in self.sequence.profiles
            ]
        )
        self.sequence.profiles[0].thermodynamics(eta)
        velocity = np.column_stack(
            [np.interp(samples, self.sequence.times, field) for field in wind.T]
        )
        increments = (
            0.5 * (velocity[:-1] + velocity[1:]) * np.diff(samples)[:, None]
        )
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
                self.sequence.at(t).thermodynamics(h)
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

    def interval(self, grid, start, end, mixing=None, *, device="cpu"):
        """Split at knots and face reversals before integrating linear flux.

        Reversal times use the precision of the requested seconds (at least
        float64). Rounding an interior reversal to a clock tick can affect
        the volume exchanged during a very short frame. If a reversal rounds
        onto a sounding knot in the accepted interval, raise ValueError.
        Use a local time origin or a wider clock to improve resolution.
        A finite frame can lie between knots whose difference overflows.
        In that case only the time fractions use scaled seconds.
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
        scale = 1.0
        if a < 0 < b and max(-a, b) > np.finfo(float).max / 2:
            scale = 0.5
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
        for axis, field in enumerate(("east", "north")):
            sides = grid.boundaries[2 * axis : 2 * axis + 2]
            if grid.shape[axis] == 1 and all(
                mode in ("closed", "deposit") for mode in sides
            ):
                continue
            left, right = (
                np.interp(levels, p.height, getattr(p, field))
                for p in self.sequence.profiles[i : i + 2]
            )
            flip = ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))
            if not np.any(flip):
                continue
            roots = _reversal_candidates(
                a, b, boundary, left[flip], right[flip]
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
        fraction = (min(before, after) + duration / 2) / span
        profile = self.sequence._interpolate(
            i, fraction, from_right=after < before
        )
        # A frame this short can lose half the significant bits of its
        # mean, even when vertical interpolation gives zero at a knot
        # without a sign change.
        if duration <= np.sqrt(np.finfo(float).eps) * span:
            profile = _short_frame_profile(
                profile,
                self.sequence.profiles[i : i + 2],
                levels,
                (a, b, clock(start), clock(stop)),
            )
        provider = self._provider(profile)
        return provider.interval(grid, start, stop, mixing, device=device)
