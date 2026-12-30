"""Steady linear Boussinesq mountain waves over a sinusoidal ridge.

See Smith & Barstad (2004), J. Atmos. Sci. 61, 1377–1391, section 3,
doi:10.1175/1520-0469(2004)061<1377:ALTOOP>2.0.CO;2. The solution assumes
uniform cross-ridge wind and buoyancy frequency, inviscid small perturbations
and a lower boundary linearized about z=0.
"""

from dataclasses import dataclass

import numpy as np

from particula.flow._citations import observe


@dataclass(frozen=True)
class MountainWave:
    """Eastward wind passing over a sinusoidal ridge in a stable atmosphere.

    Attributes:
        wind_speed: Positive upstream cross-ridge wind (m/s).
        buoyancy_frequency: Constant Brunt–Väisälä frequency (1/s).
        wavelength: Terrain wavelength (m).
        ridge_amplitude: Half the peak-to-trough terrain height (m).
    """

    wind_speed: float
    buoyancy_frequency: float
    wavelength: float
    ridge_amplitude: float

    def __post_init__(self):
        """Validate dimensional parameters of the linear solution."""
        if (
            not np.isfinite(
                [
                    self.wind_speed,
                    self.buoyancy_frequency,
                    self.wavelength,
                    self.ridge_amplitude,
                ]
            ).all()
            or min(self.wind_speed, self.buoyancy_frequency, self.wavelength)
            <= 0
            or self.ridge_amplitude < 0
        ):
            raise ValueError(
                "invalid ridge wind, stability, wavelength or amplitude"
            )

    @property
    @observe("flow.mountain", owner=lambda: MountainWave)
    def vertical_wavenumber_squared(self):
        """Squared vertical wavenumber (1/m²), negative for evanescence."""
        return (self.buoyancy_frequency / self.wind_speed) ** 2 - (
            2 * np.pi / self.wavelength
        ) ** 2

    @observe("flow.mountain", owner=lambda: MountainWave)
    def velocity(self, xyz, time=0.0, *, device="cpu"):
        """Return total east, north, and up wind (m/s) at shape (n,3) xyz (m).

        The terrain is h(x)=a cos(kx), linearized about z=0. Heights must be
        nonnegative. Supply elapsed seconds as a scalar time. Select "cpu" for
        NumPy, "warp:cpu" for direct Warp CPU or a Warp CUDA device.
        The returned host array has shape (n, 3). Both ka and |m|a must be
        small compared with one. Zero vertical wavenumber gives the
        height-independent limit.
        """
        points = np.asarray(xyz, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or np.any(points[:, 2] < 0)
            or np.ndim(time)
            or not np.isfinite(time)
        ):
            raise ValueError(
                "require finite (n,3) positions at z>=0 and a scalar time"
            )
        if not (isinstance(device, str) and device == "cpu"):
            from particula.flow.kinematic._mountain_wave_warp import sample

            return sample(self, points, device)
        x, _, z = points.T
        k = 2 * np.pi / self.wavelength
        m2 = self.vertical_wavenumber_squared
        m = np.sqrt(abs(m2))
        phase = k * (x % self.wavelength)
        a = self.ridge_amplitude * self.wind_speed
        result = np.zeros_like(points)
        if m2 >= 0:
            wave = np.sin(phase + m * z)
            result[:, 0] = self.wind_speed + a * m * wave
            result[:, 2] = -a * k * wave
        else:
            decay = np.exp(-m * z)
            result[:, 0] = self.wind_speed + a * m * decay * np.cos(phase)
            result[:, 2] = -a * k * decay * np.sin(phase)
        return result
