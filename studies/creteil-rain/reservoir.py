"""One-dimensional reconstruction of water loss and gas and particle sinks."""

from functools import lru_cache

import numpy as np
from column import A, B, C, N, props, velocity, weather
from particula.gas import get_buck_vapor_pressure as es
from scipy.special import exprel


@lru_cache
def speeds(n, wet):
    z = (np.arange(n) + 0.5) * 2000 / n
    p, T = weather(z, wet)[:2]
    rho, visc, dv, G, rh, wd, ws = props(z, wet)
    D = 118 / 760 * 1e-4 * (T / 296) ** 1.75 * 101325 / p
    # First derivative of saturation vapor density plus cooling in a local fixed-volume balance
    rs = lambda t: es(t) / (461.5 * t)
    L = 2.5e6 - 2350 * (T - 273.15)
    capacity = (
        (1 - rh)
        * rs(T)
        / (1 + (rs(T + 0.01) - rs(T - 0.01)) / 0.02 * L / (rho * 1005))
    )
    conv = p / (8.314 * T) * 35.45e-6
    grid = np.linspace(0.1, 4.6, 1801)
    vel = velocity()(z, grid)
    return z, rho, visc, dv, G, rh, D, capacity, conv, L, grid, vel


def exhaust(dose, tau, seconds):
    # remaining fraction of unit reservoir just before each gate under exponential renewal
    # and fraction of unconstrained transfer. Exact for lumped impulses.
    if tau == 0:
        return np.ones(len(dose)), np.zeros(len(dose))
    q = np.r_[0, np.cumsum(dose[:-1])]
    if np.isinf(tau):
        prior = np.exp(-q)
    else:
        h = seconds / tau
        X = q + h - h.min()
        if X[-1] < 550:
            prior = np.exp(-X) * (
                1 + np.r_[0, np.cumsum(-np.expm1(-np.diff(h)) * np.exp(X[1:]))]
            )
        else:
            prior = np.ones_like(dose)
            for i, k in enumerate(np.exp(-np.diff(h))):
                prior[i + 1] = 1 - k + k * prior[i] * np.exp(-dose[i])
    return prior * exprel(-dose), 1 - prior * np.exp(-dose)


def calc(
    a,
    w,
    depth,
    tau,
    duration,
    opening=0.0,
    width=None,
    nz=160,
    ng=64,
    gate=4.0,
    feedback=True,
):
    """Propagate ground water cohorts upward and charge each crossed air layer once."""
    d = a["diameter"] * 0.001
    keep = w > 0
    w = w[keep]
    d = d[keep]
    assert abs(sum(w) - 1) < 1e-8
    _, rho, visc, dv, G, rh, D, cap, conv, L, grid, vel = speeds(nz, 1.0)
    E = a["efficiency"][:, keep]
    phase = (np.arange(ng) + 0.5) / ng
    mass = w[None, :] * depth / ng * np.ones((ng, 1))
    ii, jj = np.where(mass > 0)
    Dnow = d[jj]
    number = mass[ii, jj] / (np.pi / 6 * Dnow**3 * 1000)
    if np.ndim(opening):
        begin = opening[keep][jj]
        arrival = begin + phase[ii] * np.minimum(
            duration - begin, duration if width is None else width
        )
        assert np.all(begin < duration)
    else:
        arrival = phase[ii] * duration
    dz = 2000 / nz
    part = gas = renewed = fullgas = water = 0.0
    cool = 0.0
    for i in range(nz):

        def rates(d0):
            v = np.interp(d0 * 1000, grid, vel[i])
            assert min(v) > 0 and np.max(d0) < 0.0046
            dt = dz / v
            re = np.sqrt(v * d0 * rho[i] / visc[i])
            X = (visc[i] / (rho[i] * dv[i])) ** (1 / 3) * re
            return v, dt, 8 * G[i] * (1 - rh[i]) * (0.78 + 0.308 * X) * dt, re

        _, _, ds, _ = rates(Dnow)
        mid = np.sqrt(Dnow**2 + ds / 2)
        v, dt, ds, re = rates(mid)
        clock = arrival - 0.5 * dt
        ix = np.floor((clock - clock.min()) / gate).astype(int)
        num = ix.max() + 1
        group = lambda y: np.bincount(ix, weights=y, minlength=num)
        elapsed = gate * np.arange(num)
        unc = 1000 * number * np.pi / 6 * ((Dnow**2 + ds) ** 1.5 - Dnow**3)
        fac, sat = exhaust(
            group(unc) / (cap[i] * dz), tau if feedback else 0, elapsed
        )
        evap = unc * fac[ix]
        water += evap.sum()
        cool = max(cool, max(sat) * cap[i] * L[i] / rho[i] / 1005)

        out = np.cbrt(Dnow**3 + 6 * evap / (np.pi * 1000 * number))
        mid = np.sqrt((out**2 + Dnow**2) / 2)
        v, dt, _, re = rates(mid)
        aerosol = (
            number
            * np.pi
            / 4
            * mid**2
            * v
            * dt
            * E[int(16 * (i + 0.5) / nz), jj]
        )
        gasrate = (
            number
            * 2
            * np.pi
            * mid
            * D[i]
            * (0.78 + 0.308 * (visc[i] / (rho[i] * D[i])) ** (1 / 3) * re)
            * dt
        )

        def collect(dose):
            b = group(dose) / dz
            hit, loss = exhaust(b, tau, elapsed)
            total = hit @ b
            if np.isinf(tau):
                assert abs(total + np.exp(-b.sum()) - 1) < 1.0e-9
            if tau > 0:
                inflow = loss[:-1].sum() * (-np.expm1(-gate / tau))
                assert abs(total - inflow - loss[-1]) < 1.0e-8
            return total * dz

        part += collect(aerosol)
        gas += conv[i] * collect(gasrate)
        renewed += sum(aerosol)
        fullgas += conv[i] * sum(gasrate)
        arrival -= dt
        Dnow = out
    check = 1000 * np.pi / 6 * number @ Dnow**3 - depth - water
    assert (
        abs(check) < 1e-9 and part <= renewed + 1e-7 and gas <= fullgas + 1.0e-8
    )
    m = min(part, depth * N / B)

    return np.array(
        [
            part * B / (depth * N),
            A * m / (depth * C),
            (depth * C - m * A) / gas,
            depth + water,
            cool,
        ]
    )
