"""Rebuild the paired CPU parcels and write figure-data.zip."""

from dataclasses import replace
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import polars as pl
from particula.dynamics import parcel as p
from particula.flow.kinematic.parcel_wind import TabulatedUpdraft
from particula.particles import get_kappa_kohler_critical_dry_diameter as cutoff
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

T0 = 288.15
P0 = 95000.0
N0 = 15295.0


def kelvin(temperature):
    """Return the diameter Kelvin length in metres."""
    return 4 * p.SIGMA / (p.RV * p.RHO_W * temperature)


def dc(s=0.02, k=0.3, temperature=T0):
    """Return the critical dry diameter in nm at s percent."""
    return cutoff(k, 1 + s / 100, kelvin(temperature)) * 1e9


def mean_d(sig, k=0.3, temperature=T0, tail=25):
    """Set the median in nm from the prescribed upper tail."""
    return dc(0.02, k, temperature) / sig ** ndtri(1 - tail / N0)


def initial(d, n, k=0.3, temperature=T0, pr=P0, rh=0.99):
    """Start a one cubic metre parcel with d in nm and n in cm⁻³."""
    e = rh * p._saturation_pressure(temperature)
    qv = e * p.RD / p.RV / (pr - e)
    return p.ParcelInitialState(
        d * 0.5e-9,
        n * 1e6,
        k,
        pr,
        temperature,
        qv,
        pr / ((p.RD + p.RV * qv) * temperature),
    )


def size_grid(b, sig, k=0.3, temperature=T0, tail=25, shift=0):
    """Split the normal quadrature at the fitted CCN quantile."""
    # Focus quadrature around activation, integrate tail by normal CDF
    x = np.interp(
        (np.arange(b + 1) + shift) / b,
        [0, 0.05, 0.9, 0.98, 1],
        [-5.7, -0.45, 2, 3.4, 5.7],
    )
    x[0], x[-1] = -5.7, 5.7
    x = np.sort(np.r_[x, ndtri(1 - tail / N0)])
    n = np.diff(ndtr(x))
    n *= N0 / n.sum()
    return mean_d(sig, k, temperature, tail) * sig ** ((x[1:] + x[:-1]) / 2), n


def added(n, mass, rho, factor):
    """Allocate salt volume in nm³ per particle by exposure."""
    # mass as salt ug per initial m3 -> per particle nm^3
    return mass * 1e12 / rho * factor / (n @ factor)


def timings(
    b, shift, w1=1.0, temperature=T0, k=0.3, sig=1.57, dt=0.25, leg=600.0
):
    """Integrate the water reference and save sulfate weights."""
    d, n = size_grid(b, sig, k, temperature, shift=shift)
    a = initial(d, n, k, temperature)
    wind = TabulatedUpdraft(
        times=np.array(
            [0.0, leg - 1, leg + 1, leg * 2 - 1, leg * 2 + 1, 3 * leg]
        ),
        speeds=w1 * np.array([1.0, 1.0, 0.0, 0.0, -1.0, -1.0]),
    )
    u = p.run_parcel(
        a, updraft=wind, steps=round(3 * leg / dt), timestep=dt, device="cpu"
    )
    t = u.time
    wet = u.wet_radius * 2e6
    lc = u.wet_radius**3 - a.dry_radius**3
    q = lc @ (a.number * p.WATER_FACTOR / a.dry_air_mass)
    budget = abs(q + u.vapor - (q[0] + u.vapor[0])).max()
    if not (budget < 1e-9 and (lc >= 0).all()):
        raise ArithmeticError("Failed check: budget < 1e-9 and (lc >= 0).all()")
    # Sample the same trajectory at the published archive cadence.
    stride = round(60 / dt)
    minute = stride * u.supersaturation[::stride].argmax()
    e = dict(
        minute_time=t[minute],
        minute_peak=u.supersaturation[minute] * 100,
        minute_count=n @ (wet[minute] > 2) / u.volume[minute],
        b=b,
        shift=shift,
        w1=w1,
        dt=dt,
        k=k,
        T=temperature,
        sig=sig,
        leg=leg,
        peak=u.supersaturation.max() * 100,
        tp=t[u.supersaturation.argmax()],
        ndpeak=n
        @ (wet[u.supersaturation.argmax()] > 2)
        / u.volume[u.supersaturation.argmax()],
        maxq=q.max() * 1000,
        cool=temperature - u.temperature.min(),
        returnRH=(1 + u.supersaturation[-1]) * 100,
        water_error=budget,
    )
    z = {
        "d": d,
        "n": n,
        "early": wet[round(100 / w1 / dt)] > 2,
        "vol": np.trapezoid(lc * (wet > 2), t, axis=0),
    }
    return z, e


def flux(u, n, mask, begin, end, diffusivity=87.0, alpha=1.0, gas=28.1):
    """Integrate the diffusion sink over one exchange interval."""
    j = (u.time >= begin - 1.0e-8) & (u.time <= end + 1.0e-8)
    t = u.time[j]
    if not (len(t) > 1):
        raise ArithmeticError("Failed check: len(t) > 1")
    dr = (
        diffusivity
        * 1.0e-4
        * 133.322368
        / u.pressure[j]
        * (u.temperature[j] / 296.0) ** 1.75
    )
    # parcel frequency from 4 pi r D [m³ s⁻¹] times #/m³
    f = (
        4
        * np.pi
        * (dr / u.volume[j])[:, None]
        * u.wet_radius[j]
        * mask[j]
        * 1.0e6
        * alpha
    )
    a = (f[1:] + f[:-1]) * 0.5 * np.diff(t)[:, None]
    rate = a @ n
    g = gas * np.exp(-np.r_[0.0, np.cumsum(rate)])
    w = (
        np.divide(
            -np.expm1(-rate), rate, out=np.ones_like(rate), where=rate > 0
        )
        * g[:-1]
    )
    absorbed = w @ a
    if not (abs(g[-1] + n @ absorbed - gas) < 2.0e-9):
        raise ArithmeticError(
            "Failed check: abs(g[-1] + n @ absorbed - gas) < 2.0e-9"
        )
    return absorbed, g[-1], t, g


def split(z, delta, mode, eff, feedback):
    """Alternate water growth and acid capture through 100 m."""
    d, n = z["d"], z["n"]
    a = initial(d, n)
    dry = a.dry_radius
    wet = p._initial_radii(a)
    w = p.WATER_FACTOR * a.number / a.dry_air_mass
    water = a.vapor + w @ (wet**3 - dry**3)
    v0 = d**3 * np.pi / 6
    amount = np.zeros_like(d)
    remaining = 28.1
    active = mode == "base"
    record = []
    k = np.full_like(d, 0.3)
    for _ in range(round(100 / delta)):
        ts = delta * np.linspace(0.0, 1.0, 5)
        # Integrate water growth between gas-transfer updates.
        u = p._cpu_reference(
            replace(a, kappa=k, dry_radius=dry), wet, ts, 1.0, True
        )
        q = u.wet_radius**3 - dry**3
        gate = q > 5e-16 / p.WATER_FACTOR
        if not active:
            cross = np.maximum.accumulate(u.supersaturation >= 0)
            gate = gate & cross[:, None]
            active = bool(cross[-1])
        forward, remaining, _, _ = flux(
            u, n, gate, 0.0, delta, alpha=eff, gas=remaining
        )
        amount += forward
        if not (abs(remaining + n @ amount - 28.1) < 1e-8):
            raise ArithmeticError(
                "Failed check: abs(remaining + n @ amount - 28.1) < 1e-8"
            )
        a = replace(
            a,
            vapor=u.vapor[-1],
            temperature=u.temperature[-1],
            pressure=u.pressure[-1],
            height=u.height[-1],
        )
        if feedback:
            va = amount * 80.043 / 62.005 * 1e12 / 1720
            k = (0.3 * v0 + 0.67 * va) / (v0 + va)
            dry = np.cbrt((v0 + va) * 6 / np.pi) * 0.5e-9
        wet = np.cbrt(q[-1] + dry**3)
        err = abs(a.vapor + w @ (wet**3 - dry**3) - water)
        if not (
            err < 1e-9 and np.isfinite(wet).all() and min(wet / dry) >= 1.0
        ):
            raise ArithmeticError(
                "Water budget or wet radius invalid after salt update"
            )
        record.append(
            [
                a.height,
                remaining,
                u.supersaturation[-1] * 100,
                n @ (wet > 1e-6) / u.volume[-1],
                err,
            ]
        )
    rec = np.array(record)
    return amount, rec[rec[:, 2].argmax(), 3], rec[:, 4].max()


def heterogeneous(
    d, n, k, w=1.0, temperature=T0, pr=P0, rh=0.99, z=100, dz=0.1
):
    """Start each class at stable equilibrium and solve on CPU."""
    k = np.broadcast_to(k, d.shape)
    ini = initial(d, n, 0.3, temperature, pr, rh)
    a = replace(ini, kappa=k)
    rd = a.dry_radius
    wet = np.array(
        [
            brentq(
                lambda x, r=r, h=h: p._equilibrium(x, r, temperature, h) - rh,
                r,
                r * np.cbrt(1 + h * rh / (1 - rh)),
                xtol=1.0e-20,
            )
            for r, h in zip(rd, k, strict=True)
        ]
    )
    if not (abs(p._equilibrium(wet, rd, temperature, k) - rh).max() < 1e-10):
        raise ArithmeticError(
            "Initial class radii do not satisfy the specified humidity"
        )
    time = np.arange(round(z / dz) + 1) * dz / w
    path = p._cpu_reference(a, wet, time, w, True)
    return diagnose(d, n, k, path)


def diagnose(d, n, k, path):
    """Count by wet size and the local Köhler slope separately."""
    a = path.initial
    wet = path.wet_radius * 2e6
    liq = (path.wet_radius**3 - a.dry_radius**3) @ (
        p.WATER_FACTOR * a.number / a.dry_air_mass
    )
    budget = abs((liq + path.vapor) - (liq[0] + path.vapor[0])).max()
    if not (
        np.isfinite(wet).all()
        and (wet >= d * 1e-3).all()
        and (path.vapor > 0).all()
        and budget < 1e-9
    ):
        raise ArithmeticError("Invalid water state or water budget")
    ss = path.supersaturation * 100
    peak = ss.argmax()
    drops = (wet > 2) @ n / path.volume
    i = np.argmin(abs(path.height - 100))

    # sign of d ln S_eq / dD, negative beyond critical diameter
    def critical(t):
        diameter = wet[t] * 1e3
        y = (diameter / d) ** 3 - 1
        above = (
            3 * k * (diameter / d) ** 3 / (y * (y + k))
            < kelvin(path.temperature[t]) * 1e9 / diameter
        )
        return n[above].sum() / path.volume[t]

    row = dict(
        smax=ss[peak],
        zp=path.height[peak],
        npk=drops[peak],
        nd=drops[i],
        n3=n[wet[i] > 3].sum() / path.volume[i],
        n5=n[wet[i] > 5].sum() / path.volume[i],
        crit=critical(i),
        v=path.volume[i],
        q=liq[i] * 1000,
        water_error=budget,
        ndend=drops[-1],
        critend=critical(-1),
        re=0.5
        * (n @ (wet[i] ** 3 * (wet[i] > 2)))
        / (n @ (wet[i] ** 2 * (wet[i] > 2))),
    )
    return row, path


def simulate(b=512):
    """Run the common water cycle, then assign neutral salts by class."""
    z, first = timings(b, 0.25, dt=0.125)
    d, n = z["d"], z["n"]
    v = d**3 * np.pi / 6
    rows = []
    retained = []
    for case, mode, feed, rate, step, speeds in [
        ("untreated", None, False, 0, 0.125, [1.0, 1.8]),
        ("sulfate", None, False, 0, 0.125, [1.0, 1.8]),
        ("fixed", "cloud", False, 1.0, 0.125, [1.8]),
        ("feedback", "cloud", True, 1.0, 0.125, [1.8]),
        ("entry", "base", True, 1.0, 0.125, [1.0]),
        ("slow", "cloud", True, 0.25, 0.125, [1.8]),
        ("refined", "cloud", True, 1.0, 0.0625, [1.8]),
    ]:
        print("Solving", case, flush=True)
        amount, peak, error = (
            split(z, step, mode, rate, feed)
            if mode
            else (np.zeros_like(n), first["ndpeak"], first["water_error"])
        )
        su = 0.0 if case == "untreated" else 15.07
        captured = 28.1 if mode else 0.0
        np.testing.assert_allclose(n @ amount, captured, rtol=0, atol=1e-6)
        vs = added(n, su * 132.14 / 96.06, 1770, z["vol"])
        # Keep the first-cloud recipients fixed. Only retained neutral
        # salt enters the second ascent. Returned gas remains inactive.
        fractions = (
            (1.0, 0.5, 0.1) if case in {"fixed", "feedback", "slow"} else (1.0,)
        )
        for fraction in fractions:
            an = captured * fraction
            target = rows if fraction == 1 else retained
            va = (
                added(n, an * 80.043 / 62.005, 1720, amount)
                if mode
                else np.zeros_like(n)
            )
            np.testing.assert_allclose(
                [
                    n @ vs * 1770e-12 * 96.06 / 132.14,
                    n @ va * 1720e-12 * 62.005 / 80.043,
                ],
                [su, an],
                rtol=1e-11,
            )
            x = np.cbrt((v + va + vs) * 6 / np.pi)
            h = (v * 0.3 + 0.67 * va + 0.61 * vs) / (v + va + vs)
            counts = {
                f"c{s:g}": n[x >= dc(s, h)].sum()
                for s in (
                    0.019,
                    0.02,
                    0.021,
                    0.04,
                    0.076,
                    0.08,
                    0.084,
                    0.1,
                    0.15,
                    0.2,
                )
            }
            for w in speeds:
                r, _ = heterogeneous(
                    x, n, h, w, z=200, dz=0.05 if not mode else 0.1
                )
                target.append(
                    dict(
                        case=case,
                        w=w,
                        first_peak_count=peak,
                        first_error=error,
                        sulfate=su,
                        nitrate=an,
                        ammonium=(an / 62.005 + 2 * su / 96.06) * 18.038,
                        outside=fraction * n[~z["early"]] @ amount[~z["early"]],
                        **counts,
                        **r,
                    )
                )
                print(target[-1], flush=True)
    with ZipFile("figure-data.zip", "w") as archive:
        for name, data in [
            ("cycle", [first]),
            ("responses", rows),
            ("retention", retained),
        ]:
            archive.writestr(
                ZipInfo(name + ".csv"),
                pl.DataFrame(data).write_csv(),
                compress_type=ZIP_DEFLATED,
            )


if __name__ == "__main__":
    simulate()
