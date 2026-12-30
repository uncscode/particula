"""Prescribed marine stratocumulus circulation from Arabas et al. (2015).

The ICMW8 case uses equations 1–2 of doi:10.5194/gmd-8-1677-2015 and the
paper-era libcloudph++ implementation (commit 37967bce, paper_GMD_2015).
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from particula._citation_guard import unqualified
from particula.flow._citations import eddy_velocity, observe
from particula.flow.profiles import VocalsProfile


@dataclass(frozen=True)
class StratocumulusEddy:
    """Periodic two-dimensional circulation with impermeable lid and floor.

    Attributes:
        width: Horizontal wavelength in metres.
        depth: Lid height above z=0 in metres.
        nominal_speed: Signed paper-era velocity parameter (m/s). The SI
            streamfunction amplitude is width times this parameter times the
            reference normalization of 1 kg/m³, divided by pi. The peak
            physical wind depends on the reference density profile.
        profile: Reference hydrostatic dry-air density and thermodynamics.
    """

    width: float = 1500.0
    depth: float = 1500.0
    nominal_speed: float = 0.6
    profile: VocalsProfile = field(default_factory=VocalsProfile)

    @unqualified
    def __post_init__(self):
        """Validate finite geometry, circulation, and the atmospheric lid."""
        if (
            not np.isfinite([self.width, self.depth, self.nominal_speed]).all()
            or min(self.width, self.depth) <= 0
        ):
            raise ValueError("require positive finite eddy width and depth")
        self.profile.sample(self.depth)

    def _angles(self, x, z):
        x, z = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        )
        if (
            not np.isfinite(x).all()
            or not np.isfinite(z).all()
            or (z < 0).any()
            or (z > self.depth).any()
        ):
            raise ValueError("require finite positions between floor and lid")
        return (x % self.width) * (2 * np.pi / self.width), z * (
            np.pi / self.depth
        )

    @observe("flow.eddy", owner=lambda: StratocumulusEddy)
    def streamfunction(self, x, z):
        """Return dry-mass streamfunction (kg/m/s) at broadcast x and z (m).

        The horizontal coordinate repeats every width. The streamfunction
        vanishes at both vertical boundaries. Positive x-wind corresponds
        to the negative vertical derivative divided by dry-air density.
        """
        phase, tilt = self._angles(x, z)
        return (
            -self.nominal_speed
            * self.width
            / np.pi
            * np.where(np.asarray(z) == self.depth, 0.0, np.sin(tilt))
            * np.cos(phase)
        )

    @observe(eddy_velocity, owner=lambda: StratocumulusEddy)
    def velocity(
        self, xyz: ArrayLike, time: float, *, device: object = "cpu"
    ) -> NDArray[np.float64]:
        """Sample east, north and upward wind (m/s) at world positions.

        Args:
            xyz: Finite array of shape (n, 3) in metres, within the vertical
                domain. Northing has no effect on the field.
            time: Finite elapsed seconds. The circulation is steady.
            device: Use "cpu" for NumPy, "warp:cpu" for a direct Warp CPU
                kernel, or a Warp CUDA device for direct CUDA evaluation.

        Returns:
            NumPy array of shape (n, 3) with sampled wind in m/s.
        """
        xyz = np.asarray(xyz, dtype=np.float64)
        if (
            xyz.ndim != 2
            or xyz.shape[1] != 3
            or not np.isfinite(xyz).all()
            or np.ndim(time) != 0
            or not np.isfinite(time)
        ):
            raise ValueError("sample finite (n,3) positions and a scalar time")
        z = xyz[:, 2]
        if (z < 0).any() or (z > self.depth).any():
            raise ValueError("wind sample outside vertical domain")
        if not (isinstance(device, str) and device == "cpu"):
            from particula.flow.kinematic._stratocumulus_warp import sample

            return sample(self, xyz, device)

        phase, tilt = self._angles(xyz[:, 0], z)
        density = self.profile.density(z)
        wind = np.zeros_like(xyz)
        wind[:, 0] = (
            self.nominal_speed
            * self.width
            / self.depth
            * np.cos(tilt)
            * np.cos(phase)
            / density
        )
        wind[:, 2] = (
            2
            * self.nominal_speed
            * np.sin(phase)
            * np.where(z == self.depth, 0.0, np.sin(tilt))
            / density
        )
        return wind
