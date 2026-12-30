"""KiD-A model atmospheres from revision dcaf19a5.

The pinned Fortran sets a smoothed reference density for mass transport.
The tabulated values are the full-level diagnosed model fields. Generation
and the source revision are documented in studies/kinematic-clouds/.
"""

from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files

import numpy as np

from particula.flow._citations import (
    kid_layer,
    kid_profile,
    kid_thermodynamics,
    observe,
)


@dataclass(frozen=True)
class KidProfile:
    """Interpolate the source temperature, pressure, vapor and density.

    Heights are metres. Linear interpolation continues to the physical
    boundaries across the source's staggered half-cell or ghost layer.
    """

    case: str

    @cached_property
    def table(self):
        """Return immutable z, T, p, dry-basis vapor, and density columns."""
        return self._source_table[0]

    @cached_property
    def _source_table(self):
        """Keep the original values as well as the loaded array identity."""
        if self.case not in ("cumulus", "stratocumulus", "column", "squall"):
            raise ValueError("unknown KiD reference atmosphere")
        resource = files("particula.flow.kinematic").joinpath(
            "data", f"{self.case}_profile.csv"
        )
        with resource.open() as stream:
            values = np.loadtxt(stream, delimiter=",", skiprows=1)
        values.setflags(write=False)
        return values, values.copy(), self.case

    def _segment(self, z):
        z = np.asarray(z, dtype=float)
        h = self.table[:, 0]
        dz = h[1] - h[0]
        if not np.isfinite(z).all() or np.any(
            (z < h[0] - dz) | (z > h[-1] + dz)
        ):
            raise ValueError("height outside KiD sounding")
        index = np.clip(np.searchsorted(h, z, side="right") - 1, 0, len(h) - 2)
        return z - h[index], index

    def _value(self, z, column):
        offset, k = self._segment(z)
        h, values = self.table[:, 0], self.table[:, column]
        return values[k] + offset * (values[k + 1] - values[k]) / (
            h[k + 1] - h[k]
        )

    @observe(kid_thermodynamics)
    def sample(self, z):
        """Return T (K), p (Pa) and vapor (kg/kg dry air) at height z (m)."""
        return tuple(self._value(z, j) for j in (1, 2, 3))

    @observe(kid_profile)
    def density(self, z):
        """Return the source reference air density in kg/m³."""
        return self._value(z, 4)

    @observe(kid_layer)
    def density_gradient(self, z):
        """Return the local vertical derivative of density, in kg/m⁴."""
        _, k = self._segment(z)
        h, rho = self.table[:, 0], self.table[:, 4]
        return (rho[k + 1] - rho[k]) / (h[k + 1] - h[k])

    @observe(kid_layer)
    def column_mass(self, bottom, top):
        """Integrate layer reference air mass per area (kg/m²) exactly."""
        bottom, top = np.broadcast_arrays(bottom, top)
        if (top < bottom).any():
            raise ValueError("inverted layer")
        h, rho = self.table[:, 0], self.table[:, 4]
        base = np.r_[0.0, np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(h))]

        def integral(z):
            offset, k = self._segment(z)
            return base[k] + 0.5 * offset * (rho[k] + self.density(z))

        return integral(top) - integral(bottom)
