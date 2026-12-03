"""Study-local binary mass-action closure. All concentrations are mol/kg water."""

import csv
from functools import lru_cache

from common import HERE
import numpy as np
from scipy.special import expit

MW = 0.01801528


@lru_cache
def _axis(chain):
    with (HERE / "baseline.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["chain"]) == int(chain)]
    x, o, mu = np.array([[float(r[k]) for k in ["m", "O", "mu_ex"]] for r in rows]).T
    return x, o, mu, (o[-1] - o[-2]) / (x[-1] - x[-2])


def binary_osmoles(m, chain=8):
    """Native binary osmoles/kg through m=1; tangent continuation above."""
    m = np.asarray(m, float)
    x, o, _, slope = _axis(chain)
    return np.interp(m, x, o) + slope * np.maximum(0.0, m - x[-1])


def mu_excess(m, chain=8):
    """Dimensionless excess potential per mobile species, same standard state."""
    m = np.asarray(m, float)
    x, _, mu, slope = _axis(chain)
    return np.interp(np.sqrt(m), np.sqrt(x), mu) + (slope / 2 - 1) * np.log(
        np.maximum(1.0, m / x[-1])
    )


@lru_cache
def _integral_axis(chain):
    m, _, mu, _ = _axis(chain)
    # mu_ex is linearly interpolated in sqrt(m). Integrate the interpolant
    # analytically so derivatives of the correction free energy remain smooth.
    a = np.diff(mu) / np.diff(np.sqrt(m))
    b = mu[:-1] - a * np.sqrt(m[:-1])
    pieces = (2.0 / 3.0) * a * np.diff(m**1.5) + b * np.diff(m)
    return a, b, np.r_[0.0, np.cumsum(pieces)]


def excess_g(m, chain=8):
    """Native binary F_ex/(RT) per kg water from the integrated excess potential."""
    m = np.asarray(m, float)
    x, _, mu, slope = _axis(chain)
    a, b, acc = _integral_axis(chain)
    v = np.minimum(m, x[-1])
    idx = np.clip(np.searchsorted(x, v) - 1, 0, len(x) - 2)
    inside = (
        acc[idx]
        + (2.0 / 3.0) * a[idx] * (v**1.5 - x[idx] ** 1.5)
        + b[idx] * (v - x[idx])
    )
    high = np.maximum(m, x[-1])
    tail = (high - x[-1]) * mu[-1] + (0.5 * slope - 1) * (
        high * np.log(high / x[-1]) - high + x[-1]
    )
    return 2 * (inside + tail)


def speciate(m, sodium_host, params):
    """Return equilibrium species and excess relative to the native binary baseline.

    Parameters are dict(chain=7 or 8, n, q, logK), natural log with standard
    molality 1 mol/kg for monomer, sodium and aggregate. Pass enabled=False for
    the exact no-association limit. The ideal common background counts only sodium.
    """
    n = np.asarray(params["n"])
    q = np.asarray(params["q"])
    chain = int(params.get("chain", 8))
    logK = np.asarray(params["logK"])
    m, h, n, q, logK = np.broadcast_arrays(
        np.asarray(m, float), np.asarray(sodium_host, float), n, q, logK
    )
    if np.any((m < 0) | (h < 0) | (n < 2) | (q < 0) | (q > n)):
        raise ValueError("Unphysical concentration or stoichiometry")
    safe = np.maximum(m, 1e-300)
    if params.get("enabled", True):
        lo = np.full(m.shape, -745.0)
        hi = np.full(m.shape, 40.0)
        for _ in range(45):
            z = (lo + hi) * 0.5
            f = expit(z)
            w = safe * expit(-z)
            u = h + safe * (1 - q / n) + w * q / n
            t = safe * (1.0 - 0.5 * (n + q - 1) / n * f)
            # The logit forms stay finite even when aggregation is vanishingly small.
            res = (
                np.log(safe / n)
                - np.logaddexp(0.0, -z)
                - n * np.log(w)
                - q * np.log(u)
                - (n + q - 1) * mu_excess(t, chain)
                - logK
            )
            hi = np.where(res > 0, z, hi)
            lo = np.where(res <= 0, z, lo)
        z = (lo + hi) * 0.5
        f = expit(z)
        w = m * expit(-z)
    else:
        f = np.zeros_like(m)
        w = m.copy()
    a = m * f / n
    u = h + m * (1 - q / n) + w * q / n
    t = m - (n + q - 1) * a * 0.5
    return dict(
        free_molality=w,
        free_sodium=u,
        aggregate_molality=a,
        associated_fraction=np.where(m > 0, f, 0.0),
        free_activity=w * np.exp(mu_excess(t, chain)),
        effective_molality=t,
        delta_log_aw=MW * (binary_osmoles(m, chain) - binary_osmoles(t, chain)),
    )


def _ideal(c):
    # Continuous limit of c*(ln c-1).
    c = np.asarray(c, float)
    return c * (np.log(np.maximum(c, 1e-300)) - 1.0)


def correction_g(m, sodium_host, params):
    """Association contribution to F/(RT) per kg water relative to no reaction."""
    s = speciate(m, sodium_host, params)
    a = s["aggregate_molality"]
    chain = params.get("chain", 8)
    return (
        _ideal(s["free_molality"])
        + _ideal(s["free_sodium"])
        + _ideal(a)
        - a * params["logK"]
        - _ideal(m)
        - _ideal(np.asarray(m) + sodium_host)
        + excess_g(s["effective_molality"], chain)
        - excess_g(m, chain)
    )
