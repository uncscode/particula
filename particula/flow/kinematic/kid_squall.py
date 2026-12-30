"""KiD-A case 605 squall-line circulation from Sławinska et al. (2009).

The case namelist and set_squall routine at KiD-A dcaf19a5 specify a
density-skewed convective core and two stratiform branches in the storm
frame. Source GATE reference densities enter the primitive twice.
"""

from functools import cached_property

import numpy as np

from particula.flow._citations import kid_normalization, kid_section, observe
from particula.flow.kinematic.kid import KidField


class KidSquallLine(KidField):
    """240 km by 12 km steady storm section with open lateral boundaries."""

    name = "squall"
    width, depth, duration = 240000.0, 12000.0, 3600.0
    periodic = False
    knots = (0.0, 3600.0)

    @cached_property
    def normalization(self):
        """Discrete reference maximum used in the Fortran convective term."""
        # rho(k) belongs to z(k)=k*250, while the primitive is evaluated
        # at zp(k)=(k-1)*250. Preserve that offset and source resolution.
        heights = np.arange(0.0, self.depth, 250.0)
        profile = self.profile
        scale = np.max(
            profile.table[:, 4]
            * np.sin(np.pi * np.minimum(heights, 11000) / 11000)
        )
        # Keep the origin of this cached factor even if the active
        # profile is later replaced. Reading it alone collects nothing.
        self._scale_source = (scale, kid_normalization(profile))
        return scale

    def _warp_parameters(self, time):
        from particula.flow.kinematic._kid_squall_warp import squall

        return squall, (self.normalization,)

    @observe(kid_section)
    def section(self, x, z, time):
        """Evaluate both storm-relative branches and the background shear."""

        def horizontal(center, width):
            phase = np.pi / 2 * np.clip((x - center) / width, -1, 1)
            return (
                2 * width / np.pi * np.sin(phase),
                np.where(abs(x - center) < width, np.cos(phase), 0.0),
            )

        def vertical(base, extent):
            angle = np.pi * np.clip((z - base) / extent, 0, 1)
            active = (z > base) & (z < base + extent)
            return (
                np.where(active, np.sin(angle), 0.0),
                np.where(
                    (z >= base) & (z < base + extent),
                    np.pi / extent * np.cos(angle),
                    0.0,
                ),
            )

        rho = self.profile.density(z + 250.0)
        drho = self.profile.density_gradient(z + 250.0)
        core, cx = horizontal(40000.0, 10000.0)
        sheet, sx = horizontal(120000.0, 40000.0)
        cv, cz = vertical(0.0, 11000.0)
        low, lz = vertical(500.0, 4000.0)
        high, hz = vertical(4500.0, 4000.0)
        conv = 10 * rho**2 * cv / self.normalization
        strat = rho * (-1.3 * low**2 + 1.5 * high**2)
        conv_z = 10 * rho * (2 * drho * cv + rho * cz) / self.normalization
        strat_z = drho * (-1.3 * low**2 + 1.5 * high**2) + rho * (
            -2.6 * low * lz + 3.0 * high * hz
        )
        return (
            core * conv + sheet * strat - 4 * z - 0.5e-4 * z * z,
            cx * conv + sx * strat,
            core * conv_z + sheet * strat_z - 4.0 - 1e-4 * z,
        )
