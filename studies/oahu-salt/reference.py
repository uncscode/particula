# %%
"""Oahu reference, forcing and pilot. Radii in µm and input pressure in hPa."""

import ast

import numpy as np
import particula as pa
import polars as pl
from particula import citations
from scipy.integrate import solve_ivp

a = pl.read_csv("inputs/plt4_data.csv").to_numpy()
np.testing.assert_(
    np.array_equal(a[:, 0], np.arange(1022)) and np.all(np.isfinite(a))
)
h0, t0, p0 = a[0, 1:4] * np.array([0.01, 1, 100]) + [0, 273.15, 0]
dh, dt, dp = (a[-1, 1:4] - a[0, 1:4]) * np.array([0.01, 1, 100]) / 1021
M = 0.01801528


def eq(d, h):
    """Return the equilibrium wet radius in µm at fractional humidity."""
    return 1.08 * d * np.cbrt(1.1 + 1 / (1 - h))


def surf(r, d):
    """Invert the equilibrium curve for the surface saturation ratio."""
    return 1 - 1 / ((r / (1.08 * d)) ** 3 - 1.1)


def air(temperature, pressure):
    """Compute gas properties at temperature in K and pressure in Pa."""
    es = pa.gas.get_buck_vapor_pressure(temperature)
    mu = pa.gas.get_dynamic_viscosity(temperature)
    k = pa.gas.get_thermal_conductivity(temperature)
    latent_heat = 2.501e6 - 2370 * (temperature - 273.15)
    diffusivity = 2.11e-5 * (temperature / 273.15) ** 1.94 * 101325 / pressure
    return es, mu, k, latent_heat, diffusivity


def fall(r, d, temperature, pressure, h, model="schiller_naumann_dense"):
    """Return the fall speed in m/s for wet and dry radii in µm."""
    es, mu, *_ = air(temperature, pressure)
    rho = (pressure - 0.378 * h * es) / (287.05 * temperature)
    return pa.particles.get_particle_settling_velocity_with_drag(
        r * 1e-6,
        1000 + 1160 * (d / r) ** 3,
        rho,
        mu,
        1.0,
        drag_model=model,
        tol=1e-11,
    )


def growth(r, d, temperature, pressure, h):
    """Return radial growth in µm/s including latent heat transfer."""
    es, mu, k, latent_heat, diffusivity = air(temperature, pressure)
    hs = surf(r, d)
    mdot = pa.dynamics.get_mass_transfer_rate_latent_heat(
        (h - hs) * es,
        4 * np.pi * r * 1e-6 * diffusivity,
        temperature,
        M,
        latent_heat,
        k,
        hs * es,
        diffusivity,
    )
    return mdot * 1e18 / (4 * np.pi * 1000 * r**2)


def weights(region="cst"):
    """Read dry size bins and convert their counts to salt mass in µg/m³."""
    raw = pl.read_csv("inputs/plt10_" + region + "_data.csv")
    records = []
    for x in raw.iter_rows(named=True):
        r = np.array(ast.literal_eval(x["bin_middle"]))
        n = np.array(ast.literal_eval(x["bin_conc"]))
        np.testing.assert_(
            (
                len(n) <= 96
                and np.all(n >= 0)
                and np.allclose(r, np.arange(len(r)) * 0.2 + 0.8)
            )
        )
        for rad, c in zip(r, n, strict=True):
            if rad >= 2.8:
                records.append(
                    (
                        x["id_number"],
                        x["timedate"],
                        x["altitude"],
                        x["duration"],
                        rad,
                        c,
                        c * rad**3 * 4 * np.pi / 3 * 2160e-9,
                    )
                )
    s = pl.DataFrame(
        records,
        schema=["slide", "stamp", "z", "duration", "dry", "n", "salt_ug"],
        orient="row",
    )
    np.testing.assert_(s.unique(["slide", "dry"]).height == s.height)
    return s


def reference():
    """Compare six size classes with all levels of the archived profile."""
    dry = np.array([2.8, 5.0, 7.4, 9.8, 12.2, 14.6])
    rows = []
    for z, h, t, p, *obs in a:
        r = eq(dry, h / 100)
        rs = eq(dry, h / 100 - (0.0011 / (1.08 * dry)) ** 1.5)
        vals = [
            fall(r, dry, t + 273.15, p * 100, h / 100, m)
            for m in ["schiller_naumann_dense", "standard"]
        ]
        for i, d in enumerate(dry):
            rows.append(
                (z, d, obs[i], r[i], rs[i], obs[i + 6], vals[0][i], vals[1][i])
            )
    df = pl.DataFrame(
        rows,
        schema=[
            "z",
            "dry",
            "r_archive",
            "r",
            "r_SI",
            "v_archive",
            "v_dense",
            "v_standard",
        ],
        orient="row",
    )
    df.write_csv("results/reference.csv")
    np.testing.assert_(
        (np.max(abs(df["r"].to_numpy() - df["r_archive"].to_numpy())) < 0.00001)
    )
    print(df.filter(pl.col("z") == 1021))


def trajectory(switch, w, kin, d=12.2, stop=7200.0):
    """Integrate one steady two-speed ascent until arrival or reversal."""

    def advance(t, y):
        z, r = y
        h = h0 + dh * z
        temperature = t0 + dt * z
        pressure = p0 + dp * z
        if not kin:
            r = eq(d, h)
        v = fall(r, d, temperature, pressure, h)
        return [
            wind - v,
            growth(r, d, temperature, pressure, h) if kin else 0.0,
        ]

    y = [10.0, eq(d, h0 + dh * 10)]
    t = 0.0
    for top, current_wind in [(switch, 1.0), (1021.0, w)]:
        wind = current_wind
        if top <= y[0] + 1e-8:
            continue

        def arrive(t, y, top=top):
            return y[0] - top

        def turn(t, y):
            return advance(t, y)[0]

        arrive.terminal = turn.terminal = True
        if turn(t, y) <= 0:
            break
        out = solve_ivp(
            advance,
            [t, stop],
            y,
            events=[arrive, turn],
            rtol=2e-8,
            atol=1.0e-9,
            max_step=20.0,
        )
        np.testing.assert_(out.success)
        y = out.y[:, -1]
        t = out.t[-1]
        if y[0] < top - 1e-7:
            break
    z, r = y
    h = h0 + dh * z
    if not kin:
        r = eq(d, h)
    v = fall(r, d, t0 + dt * z, p0 + dp * z, h)
    return (switch, w, kin, d, t, z, r, v, z >= 1021.0 - 1e-7)


if __name__ == "__main__":
    with citations.collect(label="Oahu Figure 4 and steady ascent") as c:
        reference()
        pilot = trajectory(1021, 0.22, True)
        print("Height, wet radius, speed", pilot[5:8])
        np.testing.assert_allclose(
            pilot[5:8], [1021, 39.33094, 0.171344], atol=1e-5, rtol=0
        )
    c.cite().save("results/reference-methods.json")
