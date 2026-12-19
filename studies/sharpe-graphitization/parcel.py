"""Finite evaporated vapor in separate, expanding, monodisperse parcels."""

import numpy as np
import particula as par
from heating import MOLAR, RHO, T_REF, T_ROOM, flow
from scipy.constants import R
from scipy.integrate import solve_ivp


def exchange(
    inert,
    volatility,
    alpha,
    rate,
    loading,
    *,
    wall=0.0,
    capture=0.0,
    tol=1e-9,
    diameter=180.0,
    stretch=6.0,
    load_ratio=1.0,
    diff=3e-6,
    molar=MOLAR,
    small_nm=100.0,
    profile=None,
    activation=120000.0,
    retained=1.0,
    enthalpy=100000.0,
):
    """Integrate a small/large pair on the smaller lane's clock.

    loading is the dry inlet concentration in µg m⁻³ at 298.15 K. All
    masses in the evolving parcel are normalized to the particle inlet
    mass. The export inventory includes any conversion products lost
    immediately to the exterior. Expansion at fixed pressure dilutes gas
    and particle number.
    """
    values = np.broadcast_arrays(
        *[
            np.atleast_1d(k)
            for k in (
                inert,
                volatility,
                alpha,
                rate,
                loading,
                wall,
                capture,
                activation,
                enthalpy,
            )
        ]
    )
    f, sat, accom, k_ref, load, loss, strip, activation, enthalpy = [
        np.repeat(a.ravel(), 2) for a in values
    ]
    n = f.size
    r0 = np.tile([small_nm, diameter], n // 2) * 5e-10
    seconds = np.tile([1.0, stretch], n // 2)
    load = load * np.tile([1.0, load_ratio], n // 2)
    m0 = 4 * np.pi / 3 * RHO * r0**3
    y = np.zeros((5, n))
    y[0] = 1 - f
    history = flow(300.0, 10.0) if profile is None else profile
    for j, (start, end, span) in enumerate(history):
        if j == 2:
            hot = f + y[0] + y[1]
            y[3] += strip * y[2]
            y[2] *= 1 - strip

        def rhs(t, state, start=start, end=end, span=span):
            p, c, g, _, _ = state.reshape(5, -1)
            temp = start + (end - start) * (t / span)
            m = f + p + c
            radius = r0 * np.cbrt(m)
            diffusion = diff * (temp / T_ROOM) ** 1.75
            speed = np.sqrt(8 * R * temp / (np.pi * molar))
            kn = par.particles.get_knudsen_number(3 * diffusion / speed, radius)
            correction = par.particles.get_vapor_transition_correction(
                kn, accom
            )
            transport = par.dynamics.get_first_order_mass_transport_k(
                radius, correction, diffusion
            )
            ell = par.particles.get_kelvin_radius(0.03, RHO, molar, temp)
            u = (1 / T_REF - 1 / temp) / R
            eq = (
                sat
                * 1e-6
                * T_REF
                / temp
                * np.exp(enthalpy * u + ell / radius)
                * p
                / m
            )
            ambient = load * 1e-9 * T_ROOM / temp * g
            flux = transport * (eq - ambient) / m0
            making = k_ref * np.exp(activation * u) * p
            return (
                np.array(
                    [
                        -flux - making,
                        retained * making,
                        flux - loss * g,
                        loss * g + (1 - retained) * making,
                        transport * ambient / m0,
                    ]
                )
                * seconds
            ).ravel()

        solution = solve_ivp(
            rhs,
            (0, span),
            y.ravel(),
            method="DOP853",
            rtol=tol,
            atol=tol * 0.01,
            max_step=span / 8,
        )
        if not solution.success:
            raise ValueError(solution.message)
        y = solution.y[:, -1].reshape(5, -1).copy()
        if (
            np.min(y) < -5 * tol
            or np.max(abs(f + y[:4].sum(axis=0) - 1)) > 2e-12
        ):
            raise ValueError("Invalid parcel inventory")
    if len(history) == 2:
        hot = f + y[0] + y[1]
    labels = ("hot", "mass", "product", "vapor", "removed", "gross")
    return {
        key: a.reshape((-1, 2))
        for key, a in zip(labels, (hot, f + y[0] + y[1], *y[1:]), strict=True)
    }
