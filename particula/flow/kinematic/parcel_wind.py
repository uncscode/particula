"""Time-dependent vertical wind along an air-parcel trajectory.

The monochromatic wave follows the ten-minute cirrus parcel experiment in
"Dynamical Influences on Cirrus Cloud Formation Process" (1998), JAS 55,
1940–1949. Heights are geometric
displacements in metres relative to the first forcing time.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from particula.flow._citations import observe


@dataclass(frozen=True)
class TabulatedUpdraft:
    """Piecewise-linear vertical speed with its exact displacement integral.

    Attributes:
        times: Increasing elapsed seconds starting at zero, one per knot.
        speeds: Vertical wind (m/s, positive upward) on the same knots.
    """

    times: NDArray[np.float64]
    speeds: NDArray[np.float64]

    def __post_init__(self):
        """Own immutable copies and reject an ambiguous forcing history."""
        times = np.array(self.times, dtype=float, copy=True)
        speeds = np.array(self.speeds, dtype=float, copy=True)
        if (
            times.ndim != 1
            or times.size < 2
            or speeds.shape != times.shape
            or not np.isfinite(times).all()
            or not np.isfinite(speeds).all()
            or times[0] != 0
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError(
                "require aligned finite forcing knots increasing from zero"
            )
        times.setflags(write=False)
        speeds.setflags(write=False)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "speeds", speeds)

    def _query(self, time):
        t = np.asarray(time, dtype=float)
        if (
            not np.isfinite(t).all()
            or np.any(t < 0)
            or np.any(t > np.nextafter(self.times[-1], np.inf))
        ):
            raise ValueError(
                "requested time outside the prescribed wind history"
            )
        # A nominally matching output endpoint can round one float above
        # the last knot (e.g., three 0.1 s intervals ending at 0.3 s).
        return np.minimum(t, self.times[-1])

    @cached_property
    def _cumulative_height(self):
        return np.r_[
            0.0,
            np.cumsum(
                0.5 * (self.speeds[:-1] + self.speeds[1:]) * np.diff(self.times)
            ),
        ]

    def velocity(self, time):
        """Return interpolated vertical wind (m/s) at elapsed seconds."""
        return np.interp(self._query(time), self.times, self.speeds)

    def displacement(self, time):
        """Return integrated signed vertical displacement (m) since zero."""
        t = self._query(time)
        idx = np.clip(
            np.searchsorted(self.times, t, side="right") - 1,
            0,
            len(self.times) - 2,
        )
        return self._cumulative_height[idx] + 0.5 * (
            self.speeds[idx] + self.velocity(t)
        ) * (t - self.times[idx])

    def breakpoints(self, stop):
        """Return interior forcing knots before stop time (s)."""
        stop = self._query(stop)
        return self.times[(self.times > 0) & (self.times < stop)]


@dataclass(frozen=True)
class CirrusWave:
    """Monochromatic parcel motion with an arbitrary starting phase.

    Attributes:
        amplitude: Peak vertical air speed in m/s.
        period: Wave period in seconds.
        phase: Initial phase in radians. Zero gives maximum initial ascent.
    """

    amplitude: float = 0.30
    period: float = 600.0
    phase: float = 0.0

    def __post_init__(self):
        """Check the period and amplitude of the wave."""
        if (
            not np.isfinite([self.amplitude, self.period, self.phase]).all()
            or self.period <= 0
            or self.amplitude < 0
        ):
            raise ValueError(
                "wave needs positive period and nonnegative amplitude"
            )

    def _angle(self, time):
        t = np.asarray(time, dtype=float)
        if not np.isfinite(t).all() or np.any(t < 0):
            raise ValueError("require finite nonnegative elapsed seconds")
        return 2 * np.pi * t / self.period

    @observe("flow.cirrus", owner=lambda: CirrusWave)
    def velocity(self, time):
        """Return the signed vertical speed (m/s) at elapsed seconds."""
        return self.amplitude * np.cos(self._angle(time) + self.phase)

    @observe("flow.cirrus", owner=lambda: CirrusWave)
    def displacement(self, time):
        """Return the wave's signed vertical displacement (m) since zero."""
        half = self._angle(time) / 2
        return (
            self.amplitude
            * self.period
            / np.pi
            * np.sin(half)
            * np.cos(half + self.phase)
        )

    def breakpoints(self, stop):
        """Return interior quarter periods up to stop (s)."""
        self._angle(stop)
        return np.arange(self.period / 4, stop, self.period / 4)
