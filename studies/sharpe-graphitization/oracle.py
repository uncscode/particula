"""Independent RK4 integration of the hot particle and vapor budgets."""

import math

from scipy.constants import R


def finite(
    mixture,
    d_nm,
    loading,
    loss,
    strip,
    scale=None,
    diffusion=3e-6,
    molar=0.2,
    spans=(1.0, 10.0, 1.0),
    activation=120000.0,
    peak=573.15,
    retained=1.0,
    enthalpy=100000.0,
):
    """Separate fixed-step RK4, eliminate gas by conservation.

    All calculations use SI. The external arguments use the units of
    the parcel table. No transfer, integration or trajectory functions
    from the primary calculation are reused.
    """
    import numpy as np

    inert, volatility, alpha, rate = mixture
    r0 = d_nm * 5e-10
    m0 = 4 * math.pi / 3 * 1200 * r0**3

    def derivative(y, t):
        p, c, trapped = y
        mass = inert + p + c
        vapor = 1 - mass - trapped
        radius = r0 * np.cbrt(mass)
        d = diffusion * (t / 298.15) ** 1.75
        kn = 3 * d / (radius * np.sqrt(8 * R * t / (math.pi * molar)))
        beta = (1 + kn) / (1 + kn * (1 + kn + 0.283 * alpha) / (0.75 * alpha))
        k = 4 * math.pi * d * radius * beta
        q = (1 / 573.15 - 1 / t) / R
        cs = (
            volatility
            * 1e-6
            * (573.15 / t)
            * np.exp(0.06 * molar / (1200 * radius * R * t) + enthalpy * q)
        )
        j = k / m0 * (cs * p / mass - loading * 1e-9 * 298.15 / t * vapor)
        production = p * rate * np.exp(activation * q)
        return np.array(
            [
                -j - production,
                retained * production,
                loss * vapor + (1 - retained) * production,
            ]
        )

    if scale is None:
        scale = np.where(d_nm == 100.0, 1.0, 6.0)
    refine = int(np.ceil(np.max(scale) / 6))
    state = np.array([1 - inert, np.zeros_like(r0), np.zeros_like(r0)])
    for start, end, seconds, n in [
        (298.15, peak, spans[0], 256),
        (peak, peak, spans[1], 1024),
        (peak, 298.15, spans[2], 256),
    ]:
        if np.all(end == 298.15):
            state[2] += strip * (1 - inert - state.sum(axis=0))
        n *= refine
        if seconds == 0:
            continue
        dt = seconds * scale / n
        for i in range(n):
            t = start + i * (end - start) / n
            dtemp = (end - start) / n
            k1 = dt * derivative(state, t)
            k2 = dt * derivative(state + k1 / 2, t + dtemp / 2)
            k3 = dt * derivative(state + k2 / 2, t + dtemp / 2)
            k4 = dt * derivative(state + k3, t + dtemp)
            state += (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return inert + state[0] + state[1], state[1]
