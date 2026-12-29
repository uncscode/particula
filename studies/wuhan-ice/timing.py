"""Integrate in time with an independent double-precision force balance."""

import time

import numpy as np
import polars as pl
from profiles import ei, profiles
from reference import initial
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def terminal_speed(stokes_speed, re_per_speed):
    """Solve the unit-slip sphere balance independently of the drag table."""
    forcing = stokes_speed * re_per_speed
    if forcing <= 0.2:
        return stokes_speed
    if forcing < 1.15:
        # Invert Re * (Re / 0.2)**a between the two matched forces.
        exponent = np.log(5.0) / np.log(5.0 * 1.15)
        return 0.2 * (forcing / 0.2) ** exponent / re_per_speed
    # All larger spheres in this study remain below terminal Re = 1000.
    return brentq(
        lambda v: v * (1 + 0.15 * (re_per_speed * v) ** 0.687) - stokes_speed,
        0,
        stokes_speed,
    )


def trial(a, d, mode, s, limit=1800.0, step=8.0, fixed=None, trace=False):
    """Integrate a sphere in time and optionally retain the trajectory."""
    h = a.shape[1] - 1
    p, t = a[:2, 0]
    r0 = (
        initial(s - d - a[3, 0], p / 287.05 / t, "drag") * 1.0e6
        if fixed is None
        else fixed
    )

    def rhs(sec, state):
        y, r2, area = state
        j = min(max(0, int(y)), h - 1)
        w = min(1.0, max(0.0, y - j))
        p, t, rh, wind, u, v = a[:, j] * (1 - w) + a[:, j + 1] * w
        rho = p / 287.05 / t
        r = max(r2, 1.0e-8) ** 0.5 * 1.0e-6
        st = 2 * r * r * (917 - rho) * 9.80665 / (9 * 1.64e-5)
        k = 2 * r * rho / 1.64e-5
        vel = terminal_speed(st, k)
        diffusivity = 2.11e-5 * (t / 273.15) ** 1.94 * 101325 / p
        re = k * vel
        f = (
            1 + 0.00108 * 0.71 ** (2 / 3) * re
            if mode
            else max(
                1,
                0.78
                + 0.308 * (1.64e-5 / (rho * diffusivity)) ** (1 / 3) * re**0.5,
            )
        )
        latent = 2.834e6
        resistance = 461.5 * t / (diffusivity * ei(t)) + latent / (
            0.023 * t
        ) * (latent / (461.5 * t) - 1)
        return [vel + d + wind, 2.0e12 * (rh - 1) * f / (917 * resistance), y]

    def stop(sec, state):
        return min(h - state[0], state[1] - 0.01)

    stop.terminal = True
    sol = solve_ivp(
        rhs,
        (0, limit),
        [0.0, r0 * r0, 0.0],
        events=stop,
        rtol=2.0e-7,
        atol=1.0e-8,
        dense_output=True,
        max_step=step,
    )
    np.testing.assert_(sol.success and sol.t[-1] >= 90, sol.message)
    y, r2, _ = sol.y[:, -1]
    # 60 s rectangular windows, centered on launch and launch + 60 s.
    avg = (sol.sol(90)[2] - 2 * sol.sol(30)[2] + 450 * s) / 60
    res = dict(
        v0=s,
        r0=r0,
        y60=sol.sol(60)[0],
        avg60=avg,
        end_s=sol.t[-1],
        distance=y,
        r_end=r2**0.5,
        fraction=(r2 / r0**2) ** 1.5,
        arrived=bool(y >= h - 1.0e-4),
        v_end=rhs(sol.t[-1], sol.y[:, -1])[0],
    )
    if trace:
        return res, sol
    return res


def match(a, d, m, target, step=8.0):
    """Solve for the launch speed that matches the chosen observation."""
    if target in ["y60", "avg60"]:
        return brentq(
            lambda s: trial(a, d, m, s, 95, step)[target] - 150.0,
            2.3,
            2.9,
            xtol=1.0e-7,
        )

    def score(s):
        x = trial(a, d, m, s, target, step)
        if x["arrived"]:
            return (target - x["end_s"]) * max(x["v_end"], 0.01)
        return x["distance"] - 1500

    return brentq(score, 1.45, 3.5, xtol=1.0e-6)


if __name__ == "__main__":
    tic = time.monotonic()
    ps = profiles()
    rows = []
    paths = []
    for key in ["June_IGRA", "June_30.5_114.5"]:
        a = ps[key]
        for d in [-0.25, 0.0, 0.25] if key == "June_IGRA" else [0.0]:
            for m in [0, 1]:
                for goal in ["launch", "y60", "avg60", 720, 840, 900]:
                    s = 2.5 if goal == "launch" else match(a, d, m, goal)
                    x, sol = trial(a, d, m, s, 2400, step=2.0, trace=True)
                    rows.append(
                        dict(key=key, down=d, mode=m, goal=str(goal), **x)
                    )
                    if isinstance(goal, int):
                        np.testing.assert_(abs(x["end_s"] - goal) < 0.3)
                    print(
                        key,
                        d,
                        m,
                        goal,
                        *(
                            round(x[k], 3)
                            for k in [
                                "v0",
                                "r0",
                                "y60",
                                "avg60",
                                "end_s",
                                "distance",
                                "fraction",
                                "v_end",
                            ]
                        ),
                        flush=True,
                    )
                    for t in np.arange(0, sol.t[-1], 10):
                        y, r2, _ = sol.sol(t)
                        paths.append(
                            dict(
                                key=key,
                                down=d,
                                mode=m,
                                goal=str(goal),
                                seconds=t,
                                distance=y,
                                mass_ug=4 * np.pi / 3 * 917 * r2**1.5 * 1.0e-9,
                            )
                        )
    pl.DataFrame(rows).write_csv("timing.csv")
    pl.DataFrame(paths).write_csv("paths.csv")
    print("seconds", time.monotonic() - tic)
