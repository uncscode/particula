"""Flat, reflecting-ground reference solutions for passive aerosol mass.

The steady plume uses Briggs open-country widths for distances of 100 m to
10 km downwind and averages of about 30 minutes (Briggs, 1973, pp. 13, 51,
doi:10.2172/5118833). PNNL-20990 (2011, Table A-1) lists the formulas.

Averaging conventions differ. Hanna, Briggs and Hosker (1982, p. 25,
doi:10.2172/5591108) assume about 10 minutes for the Gaussian plume model.
PNNL-20990 (p. 13) gives a 3-minute sampling time for the Pasquill-Gifford
crosswind width. The plume calculation makes no averaging-time adjustment.

The instantaneous puff uses constant diffusivities with either a Gaussian
or a top-hat profile. Its spread depends on age, so the Briggs distance
and averaging guidance does not apply. Both plume and puff assume uniform
horizontal wind and reflection at the ground.
"""

import numpy as np

from particula._citation_guard import native_real, seen_marks

# Horizontal slope, vertical slope, vertical curvature (1/m), exponent.
_BRIGGS = {
    "A": (0.22, 0.20, 0.0, 0.0),
    "B": (0.16, 0.12, 0.0, 0.0),
    "C": (0.11, 0.08, 0.0002, -0.5),
    "D": (0.08, 0.06, 0.0015, -0.5),
    "E": (0.06, 0.03, 0.0003, -1.0),
    "F": (0.04, 0.016, 0.0003, -1.0),
}


def _coordinates(x, y, z, height):
    coords = np.broadcast_arrays(
        *[np.asarray(a, dtype=float) for a in (x, y, z)]
    )
    if not all(np.all(np.isfinite(a)) for a in coords):
        raise ValueError("coordinates must be finite")
    if not np.isfinite(height) or height < 0 or np.any(coords[2] < 0):
        raise ValueError("heights above flat ground must be nonnegative")
    return coords


def _normal(distance, sigma):
    return np.exp(-0.5 * (distance / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


def _observed(result, *scopes):
    """Record completed, finite dispersion queries in an explicit scope."""
    if seen_marks() is not None and native_real(result) and np.size(result):
        from particula.citations._collection import mark

        if np.isfinite(result).all():
            for scope in scopes:
                mark(scope)
    return result


def gaussian_plume(x, y, z, *, rate, wind, height, stability):
    """Return kg/m³ at downwind x, crosswind y and height z (metres).

    Only `x`, `y` and `z` broadcast. Supply finite scalars or arrays for
    these coordinates, with `z` at or above ground. The result has their
    broadcast shape. Give one value each for the nonnegative emission
    `rate` (kg/s), positive `wind` speed (m/s), nonnegative effective source
    `height` (m) and Pasquill `stability` class (A–F).

    The Briggs open-country widths apply from 100 m to 10 km downwind for
    averages of about 30 minutes (Briggs, 1973, pp. 13, 51). For classes A
    and B the vertical width follows Pasquill's curves only below 100 m.
    It reaches 100 m at 500 m downwind for A and about 830 m for B.
    The function extrapolates for positive distances outside the Briggs
    range. For a positive rate, the concentration at `y = 0`, `z = height`
    grows without bound as `x` approaches zero from downwind. The function
    returns zero at the source plane and upwind.
    """
    x, y, z = _coordinates(x, y, z, height)
    if not np.isfinite([rate, wind]).all() or rate < 0 or wind <= 0:
        raise ValueError("require nonnegative rate and positive wind")
    if stability not in _BRIGGS:
        raise ValueError("stability must be A through F")
    ay, az, bz, exponent = _BRIGGS[stability]
    downwind = x > 0
    distance = x[downwind]
    sy = ay * distance / np.sqrt(1 + 0.0001 * distance)
    sz = az * distance * (1 + bz * distance) ** exponent
    result = np.zeros_like(x)
    result[downwind] = (
        rate
        / wind
        * _normal(y[downwind], sy)
        * (
            _normal(z[downwind] - height, sz)
            + _normal(z[downwind] + height, sz)
        )
    )
    if seen_marks() is not None and np.any(downwind):
        return _observed(result, "coupling.plume", "coupling.briggs")
    return result


def puff_concentration(
    x, y, z, *, mass, age, wind, height, diffusivity, shape="gaussian"
):
    """Return kg/m³ from one instantaneous release at (0, 0, height) in m.

    Only `x`, `y` and `z` (m) broadcast. Supply finite scalars or arrays for
    these coordinates. The result has their broadcast shape.
    Give one value each for the nonnegative puff `mass` (kg), positive
    `age` since release (s), signed x velocity `wind` (m/s) and release
    `height` (m). Both `z` and `height` must be at or above ground.
    Supply `diffusivity` as one triplet of positive finite constants in
    x, y, z order (m²/s).

    To combine puffs at one observation time, call `puff_concentration`
    once per puff with its own age and mass. Add the concentrations at
    the same coordinates.

    Choose one `shape`, `"gaussian"` (default) or `"top_hat"`.
    In free air the top hat has uniform density inside an ellipsoid with
    semi-axes sqrt(5) times the Gaussian widths, so both profiles have
    variance 2 K t along each axis. Ground reflection adds the image puff
    wherever it overlaps the direct puff.
    """
    x, y, z = _coordinates(x, y, z, height)
    k = np.asarray(diffusivity, dtype=float)
    if k.shape != (3,) or not np.isfinite(k).all() or np.any(k <= 0):
        raise ValueError("give three positive finite diffusivities")
    if not np.isfinite([mass, age, wind]).all() or mass < 0 or age <= 0:
        raise ValueError(
            "require nonnegative mass, positive age and finite wind"
        )
    sx, sy, sz = np.sqrt(2 * k * age)
    if shape == "top_hat":
        axes = np.sqrt(5.0) * np.array([sx, sy, sz])
        horizontal = ((x - wind * age) / axes[0]) ** 2 + (y / axes[1]) ** 2
        direct = horizontal + ((z - height) / axes[2]) ** 2 <= 1
        image = horizontal + ((z + height) / axes[2]) ** 2 <= 1
        volume = (4 * np.pi / 3) * np.prod(axes)
        return _observed(
            (mass / volume) * (direct.astype(float) + image),
            "coupling.puff.top_hat",
        )
    if shape != "gaussian":
        raise ValueError("shape must be gaussian or top_hat")
    return _observed(
        mass
        * _normal(x - wind * age, sx)
        * _normal(y, sy)
        * (_normal(z - height, sz) + _normal(z + height, sz)),
        "coupling.puff.gaussian",
    )
