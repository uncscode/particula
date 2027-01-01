"""Atmospheric soundings on a common physical height datum."""

from dataclasses import dataclass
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
        for name in self.__dataclass_fields__:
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
class SoundingSequence:
    """Profiles on a common height datum, timed in seconds since time_origin.

    Profiles may have different vertical sampling. All queries use the
    intersection of their height ranges. The public profiles share a
    height grid and retain the original wind measurements when reused
    in another sequence. The caller supplies the common height datum
    and measurement or synthetic origin in the provenance.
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
        # Reusing aligned profiles (including dataclasses.replace) must
        # preserve the measured segments. A new column supplies new data.
        sources = tuple(getattr(p, "_wind_source", p) for p in profiles)
        object.__setattr__(self, "_sources", sources)
        aligned = []
        for i, p in enumerate(profiles):
            source = sources[i]
            column = Sounding(
                heights,
                *p.thermodynamics(heights),
                self._vertical_wind(i, source, "east", heights),
                self._vertical_wind(i, source, "north", heights),
            )
            object.__setattr__(column, "_wind_source", source)
            aligned.append(column)
        object.__setattr__(self, "profiles", tuple(aligned))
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
        p = self._sources[i]
        z, wind = p.height, getattr(p, field)
        j = np.searchsorted(z, height)
        if z[j] == height:
            return Fraction(wind[j])
        w = (Fraction(height) - Fraction(z[j - 1])) / (
            Fraction(z[j]) - Fraction(z[j - 1])
        )
        return (1 - w) * Fraction(wind[j - 1]) + w * Fraction(wind[j])

    def _mean_wind(self, i, field, height, weight):
        """Round a linear wind once after vertical and time interpolation."""
        x = self._wind_at(i, field, height)
        y = self._wind_at(i + 1, field, height)
        exact = (1 - weight) * x + weight * y
        value = float(exact)
        if not value and exact:
            raise ValueError("float64 cannot represent the mean wind")
        return value

    def _vertical_wind(self, i, profile, field, heights, times=None):
        """Resolve small vertical residuals from the original measurements."""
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
            if times is None:
                for j in np.flatnonzero(fragile):
                    values[j] = float(self._wind_at(i, field, heights[j]))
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
        i = self.bracket(time)
        if time == self.times[i]:
            return self.profiles[i]
        if time == self.times[i + 1]:
            return self.profiles[i + 1]
        scale = self._time_scale(i)
        a, b = self.times[i : i + 2]
        w = (time * scale - a * scale) / (b * scale - a * scale)
        return self._interpolate(i, w, times=(time, time))

    def _exact_weight(self, i, times):
        """Return the fraction at a point or the exact midpoint of a frame."""
        a, b = map(Fraction, self.times[i : i + 2])
        start, stop = (
            Fraction(*np.asarray(t).item().as_integer_ratio()) for t in times
        )
        return (start + stop - 2 * a) / (2 * (b - a))

    def _interpolate(self, i, w, *, from_right=False, times=None):
        """Blend aligned columns, retaining small wind residuals at times."""
        a, b = self.profiles[i : i + 2]
        if from_right:
            a, b = b, a
        columns = []
        for field in ("temperature", "pressure", "vapor", "east", "north"):
            left, right = getattr(a, field), getattr(b, field)
            values = left * (1 - w) + right * w
            if times is not None and field in ("east", "north"):
                # A rounded time fraction can erase even a finite residual.
                scale = np.maximum(np.abs(left), np.abs(right))
                limit = 2 * np.sqrt(np.finfo(float).eps) * scale
                small = (left != right) & (
                    (np.abs(values) <= limit)
                    | (np.abs(values) < np.finfo(float).tiny)
                )
                if np.any(small):
                    exact = self._exact_weight(i, times)
                    for j in np.flatnonzero(small):
                        values[j] = self._mean_wind(
                            i, field, a.height[j], exact
                        )
            columns.append(values)
        return Sounding(a.height, *columns)
