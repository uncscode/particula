"""Dry particle absorption controls for the Sharpe literature study.

Particula provides all homogeneous sphere calculations. The separate
two-layer solution matches the fields at both spherical boundaries.
Inputs are diameters and wavelengths in nm; returned cross sections are
in square metres. The refractive index convention is n + i k, k >= 0.
"""

import numpy as np
from particula.optics import get_cross_sections, get_mie_efficiencies
from scipy.special import spherical_jn, spherical_yn

SOOT = 1.95 + 0.79j
LOW = 1.76 + 0.63j
RICH = (1.49, 0.056, 0.49)
CHAR = (1.6, 0.26, 1.5)


def index(wave, ri=RICH):
    """Power law for the imaginary index relative to 550 nm."""
    n, k, w = ri
    return n + 1j * k * (550 / np.asarray(wave)) ** w


def sphere(diameter, wave, m):
    """Return absorption and extinction with common broadcasting."""
    r, w, n = np.broadcast_arrays(
        np.asarray(diameter) * 0.5e-9, np.asarray(wave) * 1e-9, m
    )
    c = get_cross_sections(get_mie_efficiencies(r, w, n), r)
    np.testing.assert_allclose(
        c.absorption + c.scattering, c.extinction, rtol=1e-10, atol=1e-31
    )
    return np.asarray(c.absorption), np.asarray(c.extinction)


def mix(f, host, guest):
    """Maxwell–Garnett permittivity for spherical inclusions by volume."""
    h = host**2
    p = f * (guest**2 - h) / (guest**2 + 2 * h)
    return np.sqrt(h * (1 + 2 * p) / (1 - p))


def _shell(x, u, a, b, extra, asymmetry=False, coefficients=False, loss=False):
    """Dimensionless cross sections via Riccati–Bessel functions.

    Work in the size range of the study. u is core/total radius, a and b
    are core and shell index. Outgoing waves use h(1) for exp(-i omega t).
    """
    n = np.arange(1, int(np.ceil(np.max(x + 4 * np.cbrt(x)))) + extra + 1)
    x, u, a, b = (z[:, None] for z in (x, u, a, b))

    def pair(fun, z):
        v = fun(n, z)
        return z * v, v + z * fun(n, z, derivative=True)

    psi, dp = pair(spherical_jn, x)
    eta, de = pair(spherical_yn, x)
    xi, dxi = psi + 1j * eta, dp + 1j * de
    j, dj = pair(spherical_jn, a * u * x)
    p, q = pair(spherical_jn, b * u * x)
    y, z = pair(spherical_yn, b * u * x)
    t, v = pair(spherical_jn, b * x)
    g, h = pair(spherical_yn, b * x)

    inward = []

    def coefficient(ac, bs):
        # Match logarithmic derivatives at the inner and outer radii.
        w = ac * dj / j
        r = (w * p - bs * q) / (bs * z - w * y)
        d = bs * (v + r * h) / (t + r * g)
        amplitude = (dp - d * psi) / (dxi - d * xi)
        if loss:
            # Inward flux of R at a boundary is Im(R conj(Y)), with
            # Y the scaled derivative continuous with R. In vacuum
            # R = psi - amplitude*xi gives Re(amplitude) - |amplitude|².
            # At the core boundary Y = w*R for this partial wave.
            inner = (psi - amplitude * xi) * (p + r * y) / (t + r * g)
            inward.append(-w.imag * np.abs(inner) ** 2)
        return amplitude

    aa = coefficient(1 / a, 1 / b)
    bb = coefficient(a, b)
    if coefficients:
        from particula.optics import MieCoefficients

        return MieCoefficients(aa, bb, np.full(len(aa), len(n), dtype=np.int64))
    weights = 2 * (2 * n + 1) / x**2
    ext = (weights * (aa + bb).real).sum(1)
    sca = (weights * (np.abs(aa) ** 2 + np.abs(bb) ** 2)).sum(1)
    if loss:
        return ext - sca, ext, (weights * sum(inward)).sum(1)
    if asymmetry:
        p = n[:-1]
        same = (2 * n + 1) / (n * (n + 1)) * (aa * bb.conj()).real
        adjacent = (
            p
            * (p + 2)
            / (p + 1)
            * (
                aa[:, :-1] * aa[:, 1:].conj() + bb[:, :-1] * bb[:, 1:].conj()
            ).real
        )
        g_sca = 4 / x[:, 0] ** 2 * (same.sum(1) + adjacent.sum(1))
        return ext - sca, ext, g_sca
    return ext - sca, ext


def shell(diameter, wave, f, core, coat, extra=6):
    """Absorption and extinction for coated spheres, core volume fraction f."""
    args = np.broadcast_arrays(diameter, wave, f, core, coat)
    d, w, p, a, b = [q.ravel() for q in args]
    if (
        np.any((p < 0) | (p > 1))
        or np.any(d <= 0)
        or np.any(w <= 0)
        or np.any(a.imag < 0)
        or np.any(b.imag < 0)
    ):
        raise ValueError("Unphysical coated sphere")
    both = (p > 0) & (p < 1)
    c = np.empty((2, d.size))
    if (~both).any():
        c[:, ~both] = sphere(d[~both], w[~both], np.where(p == 0, b, a)[~both])
    if both.any():
        x = np.pi * d[both] / w[both]
        q = _shell(x, np.cbrt(p[both]), a[both], b[both], extra)
        c[:, both] = np.array(q) * np.pi * (d[both] * 0.5e-9) ** 2
    if (
        not np.isfinite(c).all()
        or np.any(c[0] < -1e-28)
        or np.any(c[1] < c[0] - 1e-28)
    ):
        raise ArithmeticError("Invalid shell cross section")
    return tuple(z.reshape(args[0].shape) for z in c)


def absorption(d, w, f, kind, brc=RICH, soot=SOOT):
    """Change only the treatment of a fixed volume fraction at each size."""
    b = index(w, brc)
    if kind == "external":
        return f * sphere(d, w, soot)[0] + (1 - f) * sphere(d, w, b)[0]
    if kind == "dispersed":
        return sphere(d, w, mix(f, b, soot))[0]
    if kind == "core":
        return shell(d, w, f, soot, b)[0]
    if kind == "skin":
        return shell(d, w, 1 - f, b, soot)[0]
    raise ValueError(kind)


def inventory(table):
    """Total volume and inferred soot fraction for each archive product."""
    a = table["a_org_nm3"].to_numpy() + table["a_soot_nm3"].to_numpy()
    b = sum(
        table["b_" + k + "_nm3"].to_numpy() for k in ["org", "salt", "soot"]
    )
    return (
        a,
        b,
        table["a_soot_nm3"].to_numpy() / a,
        table["b_soot_nm3"].to_numpy() / b,
    )


def diameter(volume):
    """Sphere diameter for a given volume, in consistent length units."""
    return np.cbrt(6 * volume / np.pi)
