"""Orientation-averaged cross sections of a displaced spherical inclusion.

The nonabsorbing host has radius R. The core radius is qR. The center
separation is uR, along z. This study-specific extension uses Particula's
host Mie coefficients. All lengths passed to cross_sections use nm.
"""

from functools import lru_cache

import numpy as np
from particula.optics import get_mie_coefficients
from scipy.special import (
    eval_legendre,
    gammaln,
    lpmv,
    roots_legendre,
    spherical_jn,
    spherical_yn,
)


@lru_cache(maxsize=4)
def angular(order, inner):
    """Expand angular overlaps into Legendre moments by exact quadrature."""
    # Transverse harmonics in the plane-wave basis. The opposite m gives
    # an identical trace and squared norm. Rows are core, columns host.
    v, w = roots_legendre(order + inner + 2)
    s = np.sqrt(1 - v * v)
    degree = np.arange(order + inner + 1)
    leg = eval_legendre(degree[:, None], v) * w
    blocks = []
    for m in range(inner + 1):
        n = np.arange(max(1, m), order + 1)[:, None]
        k = inner - int(m > 0) * (m - 1)
        normal = np.sqrt(
            (2 * n + 1)
            / (2 * n * (n + 1))
            * np.exp(gammaln(n - m + 1) - gammaln(n + m + 1))
        )
        p = lpmv(m, n, v)
        tau = (n * v * p - (n + m) * lpmv(m, n - 1, v)) * normal / s
        pi = m * p * normal / s
        # In circular polarization the two overlaps differ by parity.
        f = tau + pi
        products = f[:k, None, :] * f
        moments = products @ leg.T
        a, b = n[:k], n.T
        # The exact triangle rule prevents catastrophic high-order growth
        # of roundoff from nominally zero low-degree moments.
        moments *= (degree >= abs(a - b)[..., None]) & (
            degree <= (a + b)[..., None]
        )
        parity = (a + b)[..., None] + degree
        blocks.append(
            (moments * (parity % 2 == 0), moments * (parity % 2 == 1))
        )
    return blocks


def boundary(z, index, order, outgoing=False):
    """Tangential E and H factors in electric and magnetic channels."""
    n = np.arange(1, order + 1)
    j = spherical_jn(n, z)
    d = spherical_jn(n, z, derivative=True) + j / z
    if outgoing:
        y = spherical_yn(n, z)
        j = j + 1j * y
        d = d + 1j * (spherical_yn(n, z, derivative=True) + y / z)
    return np.r_[d, j], index * np.r_[j, d]


def det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def cross_sections(
    diameter,
    wavelength,
    q,
    offsets,
    host=1.5,
    core=1.95 + 0.79j,
    order=22,
    inner=11,
):
    """Return random-orientation extinction, scattering, absorption in nm²."""
    u = np.atleast_1d(np.asarray(offsets, dtype=float))
    if (
        not 0 < q <= 1
        or np.any(u < 0)
        or np.any(u + q > 1 + 1e-12)
        or not np.isrealobj(host)
        or host <= 0
        or order < inner
        or min(diameter, wavelength, inner) <= 0
        or core.imag < 0
    ):
        raise ValueError("Unphysical geometry, indices or truncation")
    x = np.pi * diameter / wavelength
    y = host * x
    # Outer-interface transmissions and internal reflection, obtained
    # by solving the two tangential field continuity conditions.
    reg, out = boundary(x, 1, order), boundary(x, 1, order, True)
    hr, ho = boundary(y, host, order), boundary(y, host, order, True)
    den = det(hr, out)
    tin, tout, reflect = (
        det(reg, out) / den,
        det(hr, ho) / den,
        -det(ho, out) / den,
    )
    # Homogeneous background and core transition operators. The core
    # needs tiny high orders for near-interface interactions.
    bg = get_mie_coefficients(host, x)
    t0 = -np.vstack((bg.electric, bg.magnetic))
    bg_diag = np.zeros((2, order), complex)
    length = min(order, t0.shape[1])
    bg_diag[:, :length] = t0[:, :length]
    cr = boundary(x * q * core, core, inner)
    t = det(boundary(y * q, host, inner), cr) / det(
        cr, boundary(y * q, host, inner, True)
    )
    # Symmetrically scale the core unknowns to balance high multipoles.
    root = np.sqrt(t)
    ell = np.arange(order + inner + 1)
    phase = ((2 * ell + 1) * 1j**ell) * spherical_jn(ell, y * u[:, None])
    n = np.arange(1, order + 1)
    ext = np.full(u.shape, -np.sum((2 * n + 1) * bg_diag.real))
    sca = np.full(u.shape, np.sum((2 * n + 1) * abs(bg_diag) ** 2))
    for m, (same, cross) in enumerate(angular(order, inner)):
        start = max(0, m - 1)
        ij = np.r_[start:order, order + start : 2 * order]
        ab = np.r_[start:inner, inner + start : 2 * inner]
        a = np.einsum("ijl,kl->kij", same, phase)
        b = np.einsum("ijl,kl->kij", cross, phase)
        p = np.concatenate(
            (np.concatenate((a, b), axis=2), np.concatenate((b, a), axis=2)),
            axis=1,
        )
        back = p.conj().transpose(0, 2, 1) * root[ab]
        forward = p * root[ab, None]
        system = np.eye(len(ab)) - (forward * reflect[ij]) @ back
        response = (tout[ij, None] * back) @ np.linalg.solve(
            system, forward * tin[ij]
        )
        diagonal = np.diagonal(response, axis1=1, axis2=2)
        multiplicity = 1 if m == 0 else 2
        ext -= multiplicity * diagonal.real.sum(axis=1)
        sca += multiplicity * (
            (abs(response) ** 2).sum(axis=(1, 2))
            + 2 * (diagonal * bg_diag.ravel()[ij].conj()).real.sum(axis=1)
        )
    result = np.column_stack((ext, sca, ext - sca)) * (
        wavelength**2 / (2 * np.pi)
    )
    if not np.all(np.isfinite(result)) or result.min() < -1e-7:
        raise ArithmeticError("Unresolved optical solution")
    return result
