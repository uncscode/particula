"""Independent CPU time-step check, including direct Particula drag."""

import time
from math import pi

import numpy as np
import polars as pl
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity_with_drag as drag,
)
from profiles import ei, profiles
from scipy.optimize import brentq


def particle(kind):
    """Return the mass and speed coefficients for the selected geometry."""
    if kind == "plate":
        return 900.0, 2.475, 900 * 0.00917 * 2**2.475, 317.0, 0.363, 0.5
    rho = 917.0 if kind == "drag" else 920.0
    return rho, 3.0, rho * 4 * pi / 3, 3.75e5, 2 / 3, 1.0


def speed(r, rho, kind):
    """Return the air-relative fall speed in m/s."""
    ice, n, k, alpha, beta, gamma = particle(kind)
    if kind == "drag":
        return drag(r, ice, rho, 1.64e-5, 1.0, tol=1e-10)
    return alpha * (k * r**n) ** beta * (1.225 / rho) ** gamma


def initial(s, rho, kind):
    """Infer launch radius in metres from the specified fall speed."""
    return brentq(lambda r: speed(r, rho, kind) - s, 2e-5, 2e-3, xtol=1.0e-14)


def run(a, kind, s, vent, dt, down=0.0, fixed=None, table=None):
    """Advance one ice inventory and account for vapor at each time step."""
    ice, n, k, *_ = particle(kind)
    p, t = a[:2, 0]
    rho = p / 287.05 / t
    r0 = fixed or initial(s - down - a[3, 0], rho, kind)
    r = r0
    m0 = m = k * r**n
    y = elapsed = x = vap = 0.0
    H = a.shape[1] - 1
    while y < H and m > 0 and elapsed < 3600:
        j = int(y)
        w = y - j
        p, t, rh, d, u, v = a[:, j] * (1 - w) + a[:, j + 1] * w
        rho = p / 287.05 / t
        vel = speed(r, rho, kind)
        dv = 2.11e-5 * (t / 273.15) ** 1.94 * 101325 / p
        mu = 1.72e-5 + 5.01e-8 * (t - 273) if vent == "archive" else 1.64e-5
        re = 2 * r * rho * vel / mu
        L = 2.834e6
        K = 0.023
        f = max(1.0, 0.78 + 0.308 * (mu / (rho * dv)) ** (1 / 3) * re**0.5)
        if vent == "archive":
            L = (
                46782.5
                + 35.8925 * t
                - 0.07414 * t * t
                + 541.5 * np.exp(-((t / 123.75) ** 2))
            ) / 0.01802
            K = 0.024
            if kind == "plate":
                assert re < 120
                z = 0.632 ** (1 / 3) * re**0.5 / 10
                f = (
                    1
                    - 0.6042 * z
                    + 2.7982 * z**2
                    - 0.31933 * z**3
                    - 0.06247 * z**4
                )
            else:
                f = 1 + 0.00108 * 0.71 ** (2 / 3) * re
        cap = r * (2 / pi if kind == "plate" else 1.0)
        F = 461.5 * t / (dv * ei(t)) + L / (K * t) * (L / (461.5 * t) - 1)
        dm = 4 * pi * cap * f * (rh - 1) / F
        if vel + d + down <= 0:
            break
        step = min(dt, (H - y) / (vel + d + down))
        if dm < 0:
            step = min(step, -m / dm)
        loss = min(-dm * step, m)
        m -= loss
        vap += loss
        r = (m / k) ** (1 / n)
        elapsed += step
        x += u * step
        y += (vel + d + down) * step
        if H - y < 1e-6:
            break
        if r < 1e-8:
            break
    assert elapsed >= 0 and abs(m + vap - m0) < m0 * 1e-10
    return dict(
        kind=kind,
        s=s,
        vent=vent,
        dt=dt,
        down=down,
        fixed=fixed is not None,
        r0_um=1e6 * r0,
        m0_ug=m0 * 1e9,
        stop_m=(7800 if H == 1500 else 7500) - y,
        elapsed_s=elapsed,
        r_um=r * 1e6,
        remaining=m / m0,
        vapor_ug=vap * 1e9,
        east_km=x / 1000,
        arrival_ms=speed(r, rho, kind) + down + d if H - y < 1e-6 else None,
    )


if __name__ == "__main__":
    start = time.monotonic()
    rows = []
    for key, a in profiles().items():
        if not key.endswith(("IGRA", "30.5_114.5")):
            continue
        for s in [2.5, 1.5] if key.startswith("June") else [1.5]:
            for kind in ["sphere", "plate", "drag"]:
                for vent in ["archive", "standard"]:
                    if kind == "plate" and vent == "standard":
                        continue
                    for dt in (
                        [10.0, 1.0, 0.25] if kind != "drag" else [1.0, 0.25]
                    ):
                        for down in (
                            [0.0, 0.25]
                            if kind == "drag" and s == 2.5
                            else [0.0]
                        ):
                            res = run(a, kind, s, vent, dt, down)
                            rows.append(dict(profile=key, **res))
                            if dt == 0.25:
                                print(
                                    key,
                                    s,
                                    kind,
                                    vent,
                                    down,
                                    *[
                                        round(res[x], 3)
                                        for x in [
                                            "r0_um",
                                            "m0_ug",
                                            "stop_m",
                                            "elapsed_s",
                                            "r_um",
                                            "remaining",
                                            "east_km",
                                        ]
                                    ],
                                    flush=True,
                                )
    pl.DataFrame(rows).write_csv("reference.csv")
    print("seconds", time.monotonic() - start)
