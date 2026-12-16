"""Continuum controls in units of initial number and mean droplet volume."""

from math import exp, expm1, gamma, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc, gammaln, i1e

N0 = 2**23  # m^-3
R0 = 30.531e-6  # m
X0 = 4 * pi * R0**3 / 3  # m^3
B = 1500.0  # s^-1
K = B * X0  # m^3/s
CLOCK = K * N0  # s^-1
TAIL = (40e-6 / R0) ** 3
EDGES = np.array([0, 0.125, 0.25, 0.5, 1, 2, TAIL, 4, 8, np.inf])
TARGETS = {"constant": 1.0, "golovin": 0.1}
POWERS = (0, 2 / 3, 1, 2)


def density(law, time, y):
    """Return number density per y = x/X0, divided by N0, at time bLt."""
    if law == "constant":
        q = 1 / (1 + time / 2)
        return q**2 * exp(-q * y)
    if law != "golovin":
        raise ValueError(law)
    root = sqrt(-expm1(-time))
    z = 2 * root * y
    ratio = 2 * i1e(z) / z if z else 1.0
    return exp(-time - (1 - root) ** 2 * y) * ratio


def spectrum(law, time, tol=1e-12):
    """Integrate absolute bin moments, including both tails, without fitting."""

    def moment(y, power):
        return y**power * density(law, time, y)

    return np.array(
        [
            [
                quad(moment, a, b, args=(power,), epsabs=tol, epsrel=tol)[0]
                for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)
            ]
            for power in POWERS
        ]
    )


def series(law, time):
    """Invert the transform as gamma components for the study times."""
    if law == "constant":
        q = 1 / (1 + time / 2)
        return np.array(
            [
                q ** (1 - p)
                * gamma(1 + p)
                * np.diff(gammainc(1 + p, q * EDGES))
                for p in POWERS
            ]
        )
    # Expand the smaller quadratic root in Catalan numbers. Each term
    # contributes an Erlang law of shape 2j+1 at common rate 2-q.
    q = exp(-time)
    rate = 2 - q
    result = np.zeros((4, len(EDGES) - 1))
    weight = q / rate
    for j in range(64):
        shape = 2 * j + 1
        for i, power in enumerate(POWERS):
            mean = exp(gammaln(shape + power) - gammaln(shape)) / rate**power
            bins = np.diff(gammainc(shape + power, rate * EDGES))
            result[i] += weight * mean * bins
        weight *= 2 * (2 * j + 1) / (j + 2) * (1 - q) / rate**2
    return result


def verify(law, time):
    """Check bin sums, Laplace transform and quadrature refinement."""
    fine = spectrum(law, time)
    np.testing.assert_allclose(fine, series(law, time), rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        fine, spectrum(law, time, 1e-8), rtol=0, atol=1e-8
    )
    constant = law == "constant"
    q = 1 / (1 + time / 2) if constant else exp(-time)
    m2 = 2 / q if constant else 2 / q**2
    np.testing.assert_allclose(
        fine.sum(axis=1)[[0, 2, 3]], [q, 1, m2], atol=0, rtol=1e-10
    )
    if constant or not time:
        np.testing.assert_allclose(
            fine[1].sum(), gamma(5 / 3) * q ** (1 / 3), atol=0, rtol=1e-10
        )
    # Characteristic solution of the transformed coagulation equation.
    for s in (0.05, 1, 10):
        a = 2 - q + s
        expected = (
            q**2 / (q + s)
            if constant
            else 2 * q / (a + sqrt(a * a - 4 * (1 - q)))
        )
        actual = quad(
            lambda y, s=s: exp(-s * y) * density(law, time, y),
            0,
            np.inf,
            epsabs=1e-12,
            epsrel=1e-12,
        )[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)
    return fine


def endpoints(bins):
    """Compute totals, water tail and inclusive number and mass CDFs."""
    number, area, mass, second = bins.sum(axis=1)
    return np.r_[
        number,
        area,
        second,
        bins[2, EDGES[:-1] >= TAIL].sum() / mass,
        bins[0].cumsum()[:-1] / number,
        bins[2].cumsum()[:-1] / mass,
    ]


def errors(bins, reference):
    """Return signed mean-observable deviations in gate units."""
    actual = endpoints(bins)
    target = endpoints(reference)
    delta = actual - target
    delta[:3] /= target[:3]
    return delta / np.r_[0.01, 0.01, 0.03, 0.01, np.full(len(delta) - 4, 0.02)]
