"""Ground-level angular controls for the prescribed 450 nm shell."""

from dataclasses import dataclass
from math import cos, exp, hypot, isfinite, pi, radians
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SkyBudget:
    """Dimensionless components per unit incident normal irradiance."""

    direct_normal: float
    direct_horizontal: float
    diffuse_scalar: float
    diffuse_horizontal: float
    upward_scalar: float

    @property
    def full_scalar(self) -> float:
        """Return the scalar integral over both hemispheres and the beam."""
        return self.direct_normal + self.diffuse_scalar + self.upward_scalar


def sky_grid(
    n_mu: int, n_phi: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return view cosine, azimuth (rad) and solid angle (sr) on a tensor grid.

    All three arrays have shape (n_mu, n_phi). Use ascending Gauss-Legendre
    nodes on (0, 1) and periodic azimuths starting at zero.
    """
    if any(isinstance(n, (bool, np.bool_)) for n in (n_mu, n_phi)):
        raise TypeError("Expected integer quadrature orders")
    n_mu, n_phi = index(n_mu), index(n_phi)
    if n_mu < 1 or n_phi < 3:
        raise ValueError("Require at least one cosine and three azimuths")
    nodes, weights = np.polynomial.legendre.leggauss(n_mu)
    step = 2 * pi / n_phi
    mu, phi = np.meshgrid(
        (nodes + 1) / 2, np.arange(n_phi) * step, indexing="ij"
    )
    return mu, phi, np.broadcast_to(weights[:, None] * (step / 2), mu.shape)


def _masked(values: ArrayLike) -> bool:
    """Inspect nested rows before NumPy can discard their masks."""
    if isinstance(values, (list, tuple)):
        return any(_masked(item) for item in values)
    return np.ma.isMaskedArray(values)


def _real(values: ArrayLike) -> NDArray[np.float64]:
    """Reject missing, complex and nonnumeric samples before conversion."""
    if _masked(values):
        raise TypeError("Expected unmasked samples")
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise TypeError("Expected real, unmasked samples")
    array = raw.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Expected finite samples")
    return array


def rotate_stokes(
    stokes: ArrayLike, angle_rad: ArrayLike
) -> NDArray[np.float64]:
    """Validate (..., 4) I,Q,U,V and passively rotate each transverse basis.

    Positive rotation takes the first axis toward the second about photon
    propagation. Supply a scalar or one angle per ray. Zero checks physicality
    without changing the basis. The output has the same shape and units.
    """
    field = _real(stokes)
    angle = _real(angle_rad)
    if field.shape[-1:] != (4,) or not field.size:
        raise ValueError("Expected nonempty I,Q,U,V vectors")
    if angle.ndim and angle.shape != field.shape[:-1]:
        raise ValueError("Expected a scalar or one rotation per ray")
    intensity, q, u, v = np.moveaxis(field, -1, 0)
    polarized = np.hypot(np.hypot(q, u), v)
    # Relative roundoff only, so even a dim ray cannot hide a violation.
    if np.any(polarized - intensity > 16 * np.finfo(float).eps * intensity):
        raise ValueError("Polarized magnitude exceeds intensity")
    # Form double angles without overflowing for finite input angles.
    x, y = np.cos(angle), np.sin(angle)
    c, s = x * x - y * y, 2 * x * y
    return np.stack((intensity, c * q + s * u, c * u - s * q, v), axis=-1)


def _beam(zenith_deg: float) -> tuple[float, float]:
    """Return normal and horizontal transmission of a unit point source."""
    if zenith_deg > 90:
        return 0.0, 0.0
    mu0 = 0.0 if zenith_deg == 90 else cos(radians(zenith_deg))
    # Rationalize the positive root of s² + 2 R mu0 s = H(2R + H).
    radius, height = 6371.0, 120.0  # km
    offset = radius * mu0
    chord_squared = height * (2 * radius + height)
    path = chord_squared / (hypot(offset, chord_squared**0.5) + offset)
    normal = exp(-0.1 * path / height)
    return normal, mu0 * normal


def integrate_sky(
    intensity: ArrayLike, *, zenith_deg: float, albedo: float, lit: bool = True
) -> SkyBudget:
    """Integrate diffuse I (sr⁻¹) sampled exactly in sky_grid order.

    Supply a complete (n_mu, n_phi) field including ground feedback for this
    albedo and solar zenith angle. Exclude the unpolarized point beam. Set
    lit=False only for the source-off control with identically zero radiance.
    """
    field = _real(intensity)
    if field.ndim != 2 or np.any(field < 0):
        raise ValueError("Expected a nonnegative two-dimensional sky")
    angles = _real(zenith_deg)
    reflectance = _real(albedo)
    if angles.ndim or reflectance.ndim:
        raise ValueError("Expected scalar zenith and albedo")
    zenith_deg, albedo = float(angles), float(reflectance)
    if not 0 <= zenith_deg <= 180 or not 0 <= albedo <= 1:
        raise ValueError("Invalid solar zenith angle or ground albedo")
    if not isinstance(lit, bool) or (not lit and field.any()):
        raise ValueError("Use a boolean source flag and zero sky if dark")
    mu, _, solid_angle = sky_grid(*field.shape)
    normal, horizontal = _beam(zenith_deg) if lit else (0.0, 0.0)
    with np.errstate(over="raise"):
        weighted = field * solid_angle
        diffuse = float(weighted.sum())
        projected = float((weighted * mu).sum())
    upward = 2 * albedo * (projected + horizontal)
    budget = SkyBudget(normal, horizontal, diffuse, projected, upward)
    if not isfinite(budget.full_scalar):
        raise ValueError("Scalar integral exceeds floating-point range")
    return budget
