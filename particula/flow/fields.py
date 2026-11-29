"""Sample uniform and vertically stratified atmospheric fields in SI units."""

from dataclasses import dataclass

import numpy as np

from particula.flow.sounding import Sounding


def _points(xyz, time):
    points = np.asarray(xyz, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or not np.isfinite(time)
    ):
        raise ValueError("sample finite (n,3) xyz and time")
    return points


@dataclass(frozen=True)
class UniformAir:
    """Uniform velocity (m/s), T (K), p (Pa) and dry-air vapor ratio."""

    velocity: tuple
    temperature: float
    pressure: float
    vapor: float

    def __post_init__(self):
        """Check velocity and positive thermodynamic inputs."""
        values = np.asarray(
            (*self.velocity, self.temperature, self.pressure, self.vapor),
            dtype=float,
        )
        if (
            values.shape != (6,)
            or not np.isfinite(values).all()
            or min(values[3:5]) <= 0
            or values[5] < 0
        ):
            raise ValueError("invalid uniform flow")
        object.__setattr__(self, "velocity", tuple(values[:3]))

    def sample(self, xyz, time, *, device="cpu"):
        """Broadcast uniform air to each world point."""
        xyz = _points(xyz, time)
        row = [*self.velocity, self.temperature, self.pressure, self.vapor]
        if device != "cpu":
            from particula.flow._sampling_warp import uniform_sample

            return uniform_sample(len(xyz), row, device)
        return np.tile(row, (len(xyz), 1))


@dataclass(frozen=True)
class SoundingAir:
    """Steady horizontally uniform measured or synthetic vertical profile."""

    sounding: Sounding

    def sample(self, xyz, time, *, device="cpu"):
        """Interpolate wind and thermodynamics against geometric height."""
        xyz = _points(xyz, time)
        z = xyz[:, 2]
        return _profile(
            self.sounding, z, z, np.ones_like(z), np.zeros_like(z), device
        )


def _profile(sounding, z, eta, jac, gradient, device):
    for level in (z, eta):
        if np.any(level < sounding.height[0] - 1e-10) or np.any(
            level > sounding.height[-1] + 1e-10
        ):
            raise ValueError("grid outside sounding coverage")
    if device != "cpu":
        from particula.flow._sampling_warp import profile_sample

        return profile_sample(sounding, z, eta, jac, gradient, device)
    u = np.interp(eta, sounding.height, sounding.east) / jac
    return np.column_stack(
        (
            u,
            np.interp(eta, sounding.height, sounding.north),
            u * gradient,
            *(
                np.interp(z, sounding.height, v)
                for v in (
                    sounding.temperature,
                    sounding.pressure,
                    sounding.vapor,
                )
            ),
        )
    )
