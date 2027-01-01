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


def _knot_or_neighbor(knot, other, wind, opposite):
    """Decide exactly whether a near-knot reversal rounds onto the knot."""
    neighbor = np.nextafter(knot, other)
    a, b, u, v, adjacent = (
        Fraction(*value.as_integer_ratio())
        for value in (knot, other, wind, opposite, neighbor)
    )
    tick = adjacent - a
    root = a + (b - a) * u / (u - v)
    # Round the absolute tick index, since the knot itself may be odd.
    return knot if round(root / tick) == a / tick else neighbor


def _short_frame_profile(profile, levels, reversals, times, threshold):
    """Retain the mean wind in layers near a reversal on a short frame."""
    a, b, start, stop = (Fraction(*t.as_integer_ratio()) for t in times)
    # For linear wind the mean equals the value at the exact midpoint.
    # Use the same layer winds as the root search. Rounding the mean at
    # profile knots before vertical interpolation can also erase it.
    weight = (start + stop - 2 * a) / (2 * (b - a))
    z = profile.height
    means = {}
    for field, (flip, left, right, roots) in reversals.items():
        centers = levels[flip]
        for j in np.flatnonzero(np.abs(roots - times[2]) <= threshold):
            level = centers[j]
            if z[0] <= level <= z[-1]:
                u = Fraction(*left[j].as_integer_ratio())
                v = Fraction(*right[j].as_integer_ratio())
                means[field, level] = float(u + (v - u) * weight)
    if not means:
        return profile
    heights = np.union1d(z, [level for _, level in means])
    wind = {
        field: np.interp(heights, z, getattr(profile, field))
        for field in ("east", "north")
    }
    for (field, level), mean in means.items():
        wind[field][np.searchsorted(heights, level)] = mean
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
        reversals = {}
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
            left = left[flip].astype(clock, copy=False)
            right = right[flip].astype(clock, copy=False)
            # The larger fractional distance can round to one even when
            # the shorter distance spans a full tick at the nearer knot.
            near_left = np.abs(left) <= np.abs(right)
            offset = np.where(near_left, left, right) / (left - right)
            roots = np.where(near_left, a, b) + (b - a) * offset
            # Rounding the offset before adding it to the knot can move a
            # crossing across the half-tick boundary in either direction.
            # The two inward tick sizes can differ at a power of two.
            for j in np.flatnonzero(roots <= np.nextafter(a, b)):
                roots[j] = _knot_or_neighbor(a, b, left[j], right[j])
            for j in np.flatnonzero(roots >= np.nextafter(b, a)):
                roots[j] = _knot_or_neighbor(b, a, right[j], left[j])
            reversals[field] = flip, left, right, roots
            if start == a and np.any(roots <= a):
                raise ValueError("clock cannot resolve wind reversal")
            unresolved_end |= np.any(roots >= b)
            stop = np.min(roots[roots > start], initial=stop)
        if stop == b and unresolved_end:
            raise ValueError("clock cannot resolve wind reversal")
        # A one-tick frame has no absolute midpoint on the caller's clock.
        # Measure from the nearer knot so the smaller interpolation weight
        # survives even when its complement rounds to one.
        before, after = start - a, b - stop
        fraction = (min(before, after) + (stop - start) / 2) / (b - a)
        profile = self.sequence._interpolate(
            i, fraction, from_right=after < before
        )
        # Near a reversal, a frame this short can lose at least half the
        # significant bits of the mean to cancellation.
        threshold = np.sqrt(np.finfo(float).eps) * (b - a)
        if reversals and stop - start <= threshold:
            profile = _short_frame_profile(
                profile,
                levels,
                reversals,
                (a, b, clock(start), clock(stop)),
                threshold,
            )
        provider = self._provider(profile)
        return provider.interval(grid, start, stop, mixing, device=device)
