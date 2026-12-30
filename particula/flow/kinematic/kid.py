"""Time-dependent KiD-A mass streamfunctions for two warm-cloud cases.

Source: Adehill/KiD-A, revision dcaf19a5, src/test_cases_2d.f90,
set_2D_Cu_wind_field and set_WMO_Case1_wind_field. Original case controls
are documented at https://adehill.github.io/KiD-A/.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from particula._citation_guard import seen_marks
from particula.flow._citations import (
    kid_controls,
    kid_section,
    kid_streamfunction,
    kid_velocity,
    observe,
)
from particula.flow.fields import _points
from particula.flow.kinematic.kid_profile import KidProfile


class KidField:
    """Continuous KiD wind derived from dry-air mass streamfunction.

    Each case supplies the streamfunction (kg/m/s) and its x and z
    derivatives. Time interpolation matches the reference forcing clock.
    """

    width: ClassVar[float]
    depth: ClassVar[float]
    duration: ClassVar[float]
    knots: ClassVar[tuple]
    name: ClassVar[str]
    periodic: ClassVar[bool]

    @cached_property
    def profile(self):
        """Atmosphere initialized on the published case grid."""
        return KidProfile(self.name)

    def _check_time(self, time):
        if (
            np.ndim(time)
            or not np.isfinite(time)
            or not 0 <= time <= self.duration
        ):
            raise ValueError("time outside the KiD case")

    def section(self, x, z, time):
        """Return psi, dpsi/dx and dpsi/dz at coordinates in metres."""
        raise NotImplementedError

    @observe(kid_streamfunction)
    def streamfunction(self, x, z, time):
        """Sample the mass streamfunction (kg/m/s) at broadcast x and z."""
        self._check_time(time)
        x, z = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        )
        if (
            not np.isfinite(x).all()
            or not np.isfinite(z).all()
            or np.any((z < 0) | (z > self.depth))
        ):
            raise ValueError("invalid KiD section coordinates")
        return self.section(x, z, time)[0]

    def _warp_parameters(self, time):
        raise NotImplementedError

    @observe(kid_velocity)
    def velocity(
        self, xyz: ArrayLike, time: float, *, device: object = "cpu"
    ) -> NDArray[np.float64]:
        """Return the east, north and up wind in m/s.

        Args:
            xyz: Positions in metres of shape (n, 3).
            time: Seconds since case initialization, inside its forcing record.
            device: NumPy on "cpu", direct Warp on "warp:cpu" or a CUDA device.

        Returns:
            Wind (m/s) with shape (n, 3) in a host array.
        """
        self._check_time(time)
        points = _points(xyz, time)
        x, z = points[:, 0], points[:, 2]
        if np.any((z < 0) | (z > self.depth)):
            raise ValueError("point outside KiD vertical domain")
        if not (isinstance(device, str) and device == "cpu"):
            from particula.flow.kinematic._kid_warp import sample

            kernel, parameters = self._warp_parameters(time)
            return sample(
                kernel, self.profile.table, points, device, parameters
            )
        _, d_dx, d_dz = self.section(x, z, time)
        density = self.profile.density(z)
        return np.column_stack(
            (-d_dz / density, np.zeros_like(z), d_dx / density)
        )


class HawaiianCumulus(KidField):
    """KiD-A case 601, its 9 km by 3 km grid and 2.7 km convective layer."""

    name = "cumulus"
    width, depth, duration = 9000.0, 3000.0, 3600.0
    periodic = False
    knots = tuple(range(0, 2401, 100)) + (3600,)

    @staticmethod
    def _controls(t):
        t = np.minimum(t, 2400.0)
        early = t <= 1500.0
        growth = np.clip((t - 900.0) / 600, 0, 1)
        decay = np.clip((t - 1500.0) / 900, 0, 1)
        strength = np.where(
            early,
            1 + 3.5 * (1 - np.cos(np.pi * growth)),
            2 + 3 * (1 + np.cos(np.pi * decay)),
        )
        shear = np.where(
            early,
            600 * (1 - np.cos(np.pi * np.maximum(t - 300.0, 0) / 600)),
            500 * (1 - np.cos(np.pi * decay)),
        )
        return strength, shear

    @observe(kid_controls, owner=lambda: HawaiianCumulus)
    def controls(self, time):
        """Interpolate crest and shear parameters on 100-second source knots."""
        self._check_time(time)
        low = 100 * np.floor(time / 100)
        f = (time - low) / 100
        a, b = self._controls(low)
        c, d = self._controls(low + 100)
        return a + (c - a) * f, b + (d - b) * f

    def _warp_parameters(self, time):
        from particula.flow.kinematic._kid_warp import cumulus

        return cumulus, self.controls(time)

    @observe(kid_section)
    def section(self, x, z, time):
        """Evaluate the Appendix A central updraft, flanks and weak shear."""
        peak, shear = self.controls(time)
        offset = x - self.width / 2
        phase = np.pi * np.clip(offset / 1800, -0.5, 0.5)
        h = np.sin(phase)
        hx = np.where(abs(offset) < 900, np.pi / 1800 * np.cos(phase), 0.0)
        lower = z < 1700
        angle = np.where(
            lower, np.pi * z / 3400, np.pi / 2 + np.pi * (z - 1700) / 2000
        )
        v = np.where((z > 0) & (z < 2700), np.sin(angle), 0.0)
        vz = np.where(
            z < 2700,
            np.cos(angle) * np.where(lower, np.pi / 3400, np.pi / 2000),
            0.0,
        )
        amp = peak * 1800 / np.pi
        return (
            amp * h * v - 0.5 * shear * (z / 2700) ** 2,
            amp * hx * v,
            amp * h * vz - shear * z / 2700**2,
        )


@dataclass(frozen=True)
class KidStratocumulus(KidField):
    """Workshop case 650 with 600–1200 s startup and a 1.5 km active layer.

    peak_speed is the prescribed nominal wind parameter in m/s. The density
    scaling in the original code changes the diagnosed maximum.
    """

    peak_speed: float = 0.25
    name = "stratocumulus"
    width, depth, duration = 1500.0, 1500.0, 10800.0
    periodic = True
    knots = (0.0, 600.0, 1200.0, 10800.0)

    def __post_init__(self):
        """Validate the prescribed updraft strength."""
        if not np.isfinite(self.peak_speed) or self.peak_speed < 0:
            raise ValueError("require finite nonnegative nominal upward wind")

    def _warp_parameters(self, time):
        from particula.flow.kinematic._kid_warp import stratocumulus

        return stratocumulus, (
            self.peak_speed * np.clip((time - 600) / 600, 0, 1),
        )

    @observe(kid_section)
    def section(self, x, z, time):
        """Evaluate the workshop streamfunction and spatial derivatives."""
        speed = self.peak_speed * np.clip((time - 600) / 600, 0, 1)
        k = 2 * np.pi / self.width
        m = np.pi / self.depth
        phase = k * (x % self.width)
        v = np.where(z == self.depth, 0.0, np.sin(m * z))
        amp = speed / k
        return (
            -amp * np.cos(phase) * v,
            speed * np.sin(phase) * v,
            -amp * m * np.cos(phase) * np.cos(m * z),
        )


@dataclass(frozen=True)
class KidColumn:
    """KiD-A case 101 warm-rain column with fixed 1 kg/m³ reference density.

    The input profiles come from the workshop's RICO sounding. An initial
    half-sine wind pulse lasts ten minutes. W2 and W3 use peaks of 2 and
    3 m/s respectively in the 3 km column.
    """

    peak_speed: float = 2.0
    profile: ClassVar[KidProfile] = KidProfile("column")

    def __post_init__(self):
        """Check the prescribed pulse strength."""
        if not np.isfinite(self.peak_speed) or self.peak_speed < 0:
            raise ValueError("require finite nonnegative peak speed")

    def history(self):
        """Return the one-second source wind schedule across one hour."""
        from particula.flow.kinematic.parcel_wind import TabulatedUpdraft

        times = np.arange(3601, dtype=float)
        winds = np.where(
            times < 600, self.peak_speed * np.sin(np.pi * times / 600), 0.0
        )
        history = TabulatedUpdraft(times, winds)
        if seen_marks() is not None and type(self) is KidColumn:
            from particula.citations._collection import mark

            mark("flow.kid.column")
        return history
