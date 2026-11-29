"""Steady, attached Gaussian dune airflow in terrain coordinates."""

from dataclasses import dataclass

import numpy as np

from particula.flow.fields import _points, _profile
from particula.flow.sounding import Sounding


@dataclass(frozen=True)
class DuneWind:
    """Gaussian ridge centered at x=0 and uniform along y, in metres."""

    sounding: Sounding
    height: float
    width: float  # Gaussian standard deviation
    lid: float

    def __post_init__(self):
        """Require an open passage and sounding coverage of the layer."""
        if not np.isfinite([self.height, self.width, self.lid]).all() or not (
            0 <= self.height < self.lid and self.width > 0
        ):
            raise ValueError(
                "require positive width and 0 <= dune height < lid"
            )
        self.sounding.thermodynamics([0.0, self.lid])

    def ground(self, x):
        """Return bed elevation above the sounding datum in metres."""
        return self.height * np.exp(-0.5 * (np.asarray(x) / self.width) ** 2)

    def _wind(self, x, eta):
        jac = 1 - self.ground(x) / self.lid
        u = np.interp(eta, self.sounding.height, self.sounding.east) / jac
        v = np.interp(eta, self.sounding.height, self.sounding.north)
        return u, v, jac

    def velocity(self, x, z):
        """Sample east, north and vertical wind (m/s) at one world position."""
        bed = self.ground(x)
        if not np.isfinite([x, z]).all() or not bed <= z <= self.lid:
            raise ValueError("wind sample outside the flow layer")
        eta = (z - bed) / (1 - bed / self.lid)
        u, v, _ = self._wind(x, eta)
        slope = -x * bed / self.width**2
        return np.array([u, v, (1 - eta / self.lid) * slope * u])

    def sample(self, xyz, time, *, device="cpu"):
        """Sample wind, T, pressure and vapor at world positions."""
        xyz = _points(xyz, time)
        x, z = xyz[:, 0], xyz[:, 2]
        h = self.ground(x)
        jac = 1 - h / self.lid
        eta = (z - h) / jac
        if np.any(eta < 0) or np.any(z > self.lid):
            raise ValueError("point outside the dune layer")
        grad = -x * h / self.width**2 * (1 - eta / self.lid)
        return _profile(self.sounding, z, eta, jac, grad, device)
