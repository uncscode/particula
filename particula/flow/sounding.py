"""Atmospheric soundings on a common physical height datum."""

from dataclasses import InitVar, dataclass, fields
from fractions import Fraction

import numpy as np

SOUNDING_COLUMNS = (
    "height_m",
    "temperature_K",
    "pressure_Pa",
    "vapor_kg_per_kg_dry_air",
    "east_m_s",
    "north_m_s",
)


@dataclass(frozen=True)
class Sounding:
    """Height above a common datum (m), T (K), p (Pa), vapor (kg/kg dry air)
    and east/north wind components (m/s) at each level.
    """

    height: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    vapor: np.ndarray
    east: np.ndarray
    north: np.ndarray

    def __post_init__(self):
        """Own a finite sorted column and reject invalid thermodynamics."""
        for column in fields(self):
            name = column.name
            a = np.array(getattr(self, name), dtype=float, copy=True)
            if (
                a.ndim != 1
                or a.shape != np.shape(self.height)
                or not np.isfinite(a).all()
            ):
                raise ValueError("sounding needs aligned finite columns")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if len(self.height) < 2 or np.any(np.diff(self.height) <= 0):
            raise ValueError("sounding heights must increase")
        if (
            np.any(self.temperature <= 0)
            or np.any(self.pressure <= 0)
            or np.any(self.vapor < 0)
        ):
            raise ValueError("invalid sounding temperature, pressure or vapor")

    @classmethod
    def from_csv(cls, path):
        """Read a normalized radiosonde table with named SI columns."""
        table = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
        if not set(SOUNDING_COLUMNS).issubset(table.dtype.names or ()):
            raise ValueError("missing required SI sounding columns")
        return cls(*(table[name] for name in SOUNDING_COLUMNS))

    def thermodynamics(self, z):
        """Interpolate T, p and vapor at geometric heights in metres."""
        if (
            not np.isfinite(z).all()
            or np.any(np.asarray(z) < self.height[0])
            or np.any(np.asarray(z) > self.height[-1])
        ):
            raise ValueError("height outside sounding")
        return tuple(
            np.interp(z, self.height, field)
            for field in (self.temperature, self.pressure, self.vapor)
        )


@dataclass(frozen=True)
class _AlignedSounding(Sounding):
    """Carry measured wind segments through edits to unrelated columns."""

    # replace() forwards init variables. Keep a snapshot of the aligned
    # arrays alongside each source, outside the six public data fields.
    _segments: InitVar[dict | None] = None

    def __post_init__(self, _segments):
        """Discard only segments affected by an edit after alignment."""
        super().__post_init__()
        retained = {}
        for name, (z, wind, source) in (_segments or {}).items():
            if np.array_equal(z, self.height) and np.array_equal(
                wind, getattr(self, name)
            ):
                retained[name] = (self.height, getattr(self, name), source)
        object.__setattr__(self, "_segments", retained)


@dataclass(frozen=True)
class SoundingSequence:
    """Profiles on a common height datum, timed in seconds since time_origin.

    Profiles may have different vertical sampling. All queries use the
    intersection of their height ranges. The public profiles share a
    height grid and retain original measurements for each unchanged wind
    component when reused. Editing heights replaces both wind segments.
    The caller supplies the common height datum and measurement or
    synthetic origin in the provenance.
    """

    times: tuple
    profiles: tuple
    time_origin: str
    provenance: str

    def __post_init__(self):
        """Check that every profile shares a nonempty height/time domain."""
        times = np.asarray(self.times, dtype=float)
        profiles = tuple(self.profiles)
        if (
            times.ndim != 1
            or len(times) < 2
            or len(times) != len(profiles)
            or not np.isfinite(times).all()
            or np.any(times[1:] <= times[:-1])
        ):
            raise ValueError(
                "supply at least two ordered finite sounding times"
            )
        if not all(isinstance(p, Sounding) for p in profiles):
            raise TypeError("each profile must be a normalized SI Sounding")
        if not all(
            isinstance(s, str) and s.strip()
            for s in (self.time_origin, self.provenance)
        ):
            raise ValueError("supply the time origin and profile provenance")
        lo = max(p.height[0] for p in profiles)
        hi = min(p.height[-1] for p in profiles)
        if lo >= hi:
            raise ValueError("sounding profiles need overlapping height ranges")
        # The union of vertical knots preserves every piecewise linear segment.
        heights = np.unique(np.concatenate([p.height for p in profiles]))
        heights = heights[(heights >= lo) & (heights <= hi)]
        sources = []
        for p in profiles:
            segments = getattr(p, "_segments", {})
            sources.append(
                {
                    name: segments[name][2]
                    if name in segments
                    else (p.height, getattr(p, name))
                    for name in ("east", "north")
                }
            )
        object.__setattr__(self, "_sources", tuple(sources))
        aligned = []
        underflow = []
        for i, p in enumerate(profiles):
            lost = {}
            east = self._vertical_wind(i, "east", heights, lost=lost)
            north = self._vertical_wind(i, "north", heights, lost=lost)
            underflow.append(lost)
            aligned.append(
                _AlignedSounding(
                    heights,
                    *p.thermodynamics(heights),
                    east,
                    north,
                    _segments={
                        "east": (heights, east, sources[i]["east"]),
                        "north": (heights, north, sources[i]["north"]),
                    },
                )
            )
        object.__setattr__(self, "profiles", tuple(aligned))
        object.__setattr__(self, "_alignment_underflow", tuple(underflow))
        object.__setattr__(self, "times", tuple(times))

    @classmethod
    def from_csv(cls, path, *, time_origin, provenance):
        """Read profiles grouped by increasing time_s using named SI columns."""
        table = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
        if not {"time_s", *SOUNDING_COLUMNS}.issubset(table.dtype.names or ()):
            raise ValueError("missing time_s or required SI sounding columns")
        times = table["time_s"]
        if not np.isfinite(times).all() or np.any(times[1:] < times[:-1]):
            raise ValueError("order sounding rows by finite time then height")
        knots = np.unique(times)
        profiles = tuple(
            Sounding(*(block[k] for k in SOUNDING_COLUMNS))
            for block in np.split(table, np.searchsorted(times, knots[1:]))
        )
        return cls(tuple(knots), profiles, time_origin, provenance)

    def bracket(self, time):
        """Return the lower interval index, including at the last record."""
        if not np.isfinite(time) or not self.times[0] <= time <= self.times[-1]:
            raise ValueError("time outside sounding sequence")
        return min(
            int(np.searchsorted(self.times, time, side="right")) - 1,
            len(self.times) - 2,
        )

    def _time_scale(self, i):
        """Halve times if the finite knots could overflow on subtraction."""
        a, b = self.times[i : i + 2]
        if a < 0 < b and max(-a, b) > np.finfo(float).max / 2:
            return 0.5
        return 1.0

    def _wind_at(self, i, field, height):
        """Interpolate an original wind segment without rounding."""
        z, wind = self._sources[i][field]
        j = np.searchsorted(z, height)
        if z[j] == height:
            return Fraction(wind[j])
        w = (Fraction(height) - Fraction(z[j - 1])) / (
            Fraction(z[j]) - Fraction(z[j - 1])
        )
        return (1 - w) * Fraction(wind[j - 1]) + w * Fraction(wind[j])

    def _mean_wind(self, i, field, height, weight, underflow=None):
        """Round once, deferring underflow checks for intermediate knots."""
        x = self._wind_at(i, field, height)
        y = self._wind_at(i + 1, field, height)
        exact = (1 - weight) * x + weight * y
        value = float(exact)
        if not value and exact:
            if underflow is None:
                raise ValueError("float64 cannot represent the mean wind")
            underflow.add(field)
        return value

    def _vertical_wind(
        self, i, field, heights, profile=None, times=None, *, lost=None
    ):
        """Resolve small vertical residuals from the original measurements."""
        if profile is None:
            z, wind = self._sources[i][field]
        else:
            z, wind = profile.height, getattr(profile, field)
        if np.array_equal(z, heights):
            return wind
        upper = np.searchsorted(z, heights).clip(1, len(z) - 1)
        lower = upper - 1
        width = z[upper] - z[lower]
        values = wind[lower] * ((z[upper] - heights) / width)
        values += wind[upper] * ((heights - z[lower]) / width)
        scale = np.maximum(np.abs(wind[lower]), np.abs(wind[upper]))
        fragile = (
            np.abs(values) <= 2 * np.sqrt(np.finfo(float).eps) * scale
        ) | (np.abs(values) < np.finfo(float).tiny)
        fragile &= (scale > 0) & (heights != z[upper]) & (heights != z[lower])
        if np.any(fragile):
            if lost is not None:
                for j in np.flatnonzero(fragile):
                    exact = self._wind_at(i, field, heights[j])
                    values[j] = float(exact)
                    if not values[j] and exact:
                        lost.setdefault(field, []).append(j)
            else:
                weight = self._exact_weight(i, times)
                for j in np.flatnonzero(fragile):
                    values[j] = self._mean_wind(i, field, heights[j], weight)
        return values

    def _thermodynamics(self, time, height):
        """Sample parcel thermodynamics independently of the wind field."""
        i = self.bracket(time)
        a, b = self.times[i : i + 2]
        scale = self._time_scale(i)
        w = (time * scale - a * scale) / (b * scale - a * scale)
        left, right = (
            p.thermodynamics(height) for p in self.profiles[i : i + 2]
        )
        return (1 - w) * np.asarray(left) + w * np.asarray(right)

    def at(self, time):
        """Return the interpolated SI column at one time in seconds.

        Preserve small residuals when opposing winds nearly cancel. Raise
        ValueError if a nonzero residual rounds to zero in the profile.
        """
        return self._at(time)

    def _at(self, time, levels=None):
        """Require representable wind only at the requested sample heights."""
        i = self.bracket(time)
        for knot in (i, i + 1):
            if time == self.times[knot] and not self._alignment_underflow[knot]:
                return self._layer_profile(
                    self.profiles[knot], i, levels, (time, time)
                )
        scale = self._time_scale(i)
        a, b = self.times[i : i + 2]
        w = (time * scale - a * scale) / (b * scale - a * scale)
        return self._interpolate(i, w, times=(time, time), levels=levels)

    def _exact_weight(self, i, times):
        """Return the fraction at a point or the exact midpoint of a frame."""
        a, b = map(Fraction, self.times[i : i + 2])
        start, stop = (
            Fraction(*np.asarray(t).item().as_integer_ratio()) for t in times
        )
        return (start + stop - 2 * a) / (2 * (b - a))

    @staticmethod
    def _blend_wind(left, right, w):
        """Flag small means that a rounded time fraction could erase."""
        constant = left == right
        values = np.where(constant, left, left * (1 - w) + right * w)
        scale = np.maximum(np.abs(left), np.abs(right))
        limit = 2 * np.sqrt(np.finfo(float).eps) * scale
        small = ~constant & (
            (np.abs(values) <= limit) | (np.abs(values) < np.finfo(float).tiny)
        )
        return values, small

    def _interpolate(self, i, w, *, times, from_right=False, levels=None):
        """Blend aligned columns, retaining small wind residuals at times."""
        a, b = self.profiles[i : i + 2]
        if from_right:
            a, b = b, a
        underflow = set() if levels is not None else None
        columns = []
        for field in ("temperature", "pressure", "vapor", "east", "north"):
            left, right = getattr(a, field), getattr(b, field)
            if field in ("east", "north"):
                values, small = self._blend_wind(left, right, w)
                # Two apparent zeros may hide opposite winds at an inserted
                # height. Revisit their exact mean even at a sounding knot.
                for lost in self._alignment_underflow[i : i + 2]:
                    if field in lost:
                        small[lost[field]] = True
                if np.any(small):
                    exact = self._exact_weight(i, times)
                    for j in np.flatnonzero(small):
                        values[j] = self._mean_wind(
                            i, field, a.height[j], exact, underflow
                        )
            else:
                values = left * (1 - w) + right * w
            columns.append(values)
        return self._layer_profile(
            Sounding(a.height, *columns), i, levels, times, underflow
        )

    def _layer_profile(self, profile, i, levels, times, underflow=None):
        """Resolve winds at the requested heights before spatial sampling."""
        if levels is None:
            return profile
        if (
            not underflow
            and np.all(profile.east == profile.east[0])
            and np.all(profile.north == profile.north[0])
        ):
            return profile
        z = profile.height
        levels = np.clip(levels, z[0], z[-1])
        heights = np.union1d(z, levels)
        if not underflow and len(heights) == len(z):
            return profile
        winds = []
        for field in ("east", "north"):
            values = self._vertical_wind(i, field, heights, profile, times)
            if underflow and field in underflow:
                # Even two rounded zeros can bracket a nonzero layer wind.
                # Only the requested heights need representable values.
                weight = self._exact_weight(i, times)
                values = values.copy()
                for j in np.flatnonzero(np.isin(heights, levels)):
                    values[j] = self._mean_wind(i, field, heights[j], weight)
            winds.append(values)
        return Sounding(heights, *profile.thermodynamics(heights), *winds)
