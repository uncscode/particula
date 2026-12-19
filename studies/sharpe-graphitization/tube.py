"""Stress the parcel comparison with radial diffusion and cooling.

The independent coordinate is the time along a mean-speed streamline.
Temperature is prescribed and radially uniform. These are axisymmetric
transport sensitivity tests, not predictions for a specific instrument.
"""

import numpy as np
import particula as par
import polars as pl
from heating import RHO, T_REF, T_ROOM
from scipy.constants import R
from scipy.integrate import solve_ivp


def tube(
    material,
    diam,
    loading,
    seconds,
    *,
    n,
    wall,
    strip,
    cool,
    bore,
    plug=False,
    peak=T_REF,
):
    """March a laminar column with radial vapor diffusion through the heater."""
    # The grid maps the same fractional streamlines through a change of bore.
    edge = np.linspace(0, 1, n + 1)
    area = np.diff(edge**2)
    velocity = 2 - edge[1:] ** 2 - edge[:-1] ** 2
    if plug:
        velocity[:] = 1.0
    weight = area * velocity
    r0 = 0.5e-9 * diam
    m0 = 4 * np.pi / 3 * RHO * r0**3
    f = material["inert"]
    molar = material["molar"]
    reactive = material["rate"] > 0
    y = np.zeros((3 if reactive else 2) * n + 1)
    gas_slice = slice(n, 2 * n)

    def product(state):
        return state[2 * n : -1] if reactive else 0.0

    y[:n] = 1 - f
    stages = [
        (T_ROOM, peak, 0.2 * seconds),
        (peak, peak, 0.8 * seconds),
        (peak, T_ROOM, seconds * cool),
    ]
    faces = 2 * np.arange(1, n)
    removed = hot = 0.0
    for j, (start, end, span) in enumerate(stages):
        radius = 0.0125 if j < 2 else bore
        if j == 2:
            hot = f + weight @ (y[:n] + product(y))
            removed = strip * (weight @ y[gas_slice])
            y[gas_slice] *= 1 - strip

        def rhs(t, values, start=start, end=end, span=span, radius=radius, j=j):
            p, gas = values[:n], values[gas_slice]
            mass = f + p + product(values)
            temp = start + (end - start) * (t / span)
            particle = r0 * np.cbrt(mass)
            diff = material["diffusion"] * (temp / T_ROOM) ** 1.75
            speed = np.sqrt(8 * R * temp / (np.pi * molar))
            kn = par.particles.get_knudsen_number(3 * diff / speed, particle)
            beta = par.particles.get_vapor_transition_correction(
                kn, material["alpha"]
            )
            k = par.dynamics.get_first_order_mass_transport_k(
                particle, beta, diff
            )
            kelvin = par.particles.get_kelvin_radius(0.03, RHO, molar, temp)
            surface = (
                material["saturation"]
                * 1e-6
                * T_REF
                / temp
                * np.exp(1e5 / R * (1 / T_REF - 1 / temp) + kelvin / particle)
                * p
                / mass
            )
            ambient = gas * (loading * 1e-9) * T_ROOM / temp
            loss = (surface - ambient) * k / m0
            # Equal and opposite exchanges at internal faces. The center
            # and neutral wall have zero flux. Other walls are Dirichlet.
            factor = diff / radius**2
            radial = np.zeros(n + 1)
            radial[1:-1] = faces * factor * np.diff(gas)
            if wall != "neutral" and j == 2:
                external = 0 if wall == "sink" else 50.0 / loading
                radial[-1] = 4 * n * factor * (external - gas[-1])
            converting = (
                material["rate"]
                * p
                * np.exp(material["activation"] / R * (1 / T_REF - 1 / temp))
                if reactive
                else 0.0
            )
            change = np.empty_like(values)
            change[:n] = -(loss + converting) / velocity
            change[gas_slice] = (loss + np.diff(radial) / area) / velocity
            if reactive:
                change[2 * n : -1] = converting / velocity
            change[-1] = -radial[-1]
            return change

        answer = solve_ivp(
            rhs,
            (0, span),
            y,
            method="BDF",
            rtol=1e-7,
            atol=1e-10,
            max_step=span / 12,
        )
        if not answer.success:
            raise RuntimeError(answer.message)
        y = answer.y[:, -1].copy()
        balance = (
            f + weight @ (y[:n] + y[gas_slice] + product(y)) + removed + y[-1]
        )
        if np.min(y[:-1]) < -1e-7 or abs(balance - 1) > 1e-7:
            raise ValueError((np.min(y[:-1]), balance))
    return dict(
        hot=hot,
        exit=f + weight @ (y[:n] + product(y)),
        gas=weight @ y[gas_slice],
        wall_removed=y[-1],
        stripped=removed,
        error=abs(balance - 1),
    )


def sweep(number, resolution=(12, 24, 48)):
    """Try three cooling wall conditions and a shorter narrow tube."""
    fit = number.filter(
        (pl.col("path") == "evaporation") & (pl.col("multiple") == 1)
    ).row(0, named=True)
    base = fit["large_load"]
    rows = []
    for n in resolution:
        for protocol, wall, bore, cool, plug in [
            ("wide", "neutral", 0.0125, 0.5, False),
            ("wide", "sink", 0.0125, 0.5, False),
            ("wide", "source", 0.0125, 0.5, False),
            ("narrow", "neutral", 0.00315, (0.00315 / 0.0125) ** 2, False),
            ("plug", "neutral", 0.0125, 0.5, True),
        ]:
            cases = [(200.0, 0.9, 8, 0.0)]
            for dilution in [16] if plug else [16, 45]:
                cases.extend(
                    (400.0, 9.4, dilution, strip) for strip in (0.0, 0.99)
                )
            for diameter, duration, factor, strip in cases:
                result = tube(
                    fit,
                    diameter,
                    base / factor,
                    duration,
                    n=n,
                    wall=wall,
                    strip=strip,
                    cool=cool,
                    bore=bore,
                    plug=plug,
                )
                rows.append(
                    dict(
                        protocol=protocol,
                        wall=wall,
                        n=n,
                        diameter=diameter,
                        dilution=factor,
                        strip=strip,
                        **result,
                    )
                )
    return pl.DataFrame(rows)


def check(t, cooled):
    """Check the radial refinement and plug-flow reduction against parcels."""
    coarse = t.filter(pl.col("n") == 24)
    fine = t.filter(pl.col("n") == 48)
    error = (coarse["exit"] - fine["exit"]).abs().max()
    assert error < 0.002
    plug = fine.filter(pl.col("protocol") == "plug")
    plain = cooled.filter(
        (pl.col("model") == "original")
        & (pl.col("ratio") == 0.5)
        & (pl.col("wall") == 0)
        & pl.col("capture").is_in([0.0, 0.99])
    ).sort("capture")
    np.testing.assert_allclose(
        plug["exit"].to_numpy(),
        np.r_[plain["small"][0], plain["long"].to_numpy()],
        atol=2e-6,
        rtol=0,
    )
    print("Largest 24 to 48 annulus change", error)


def temperature_sweep(number, fits, split):
    """Run both single-size paths through the same laminar tube."""
    row = number.filter(
        (pl.col("path") == "conversion") & (pl.col("multiple") == 1)
    ).row(0, named=True)
    comp = fits.row(0, named=True)
    stable = row | dict(
        inert=comp["large_inert"], alpha=comp["alpha"], rate=0.0
    )
    rows = []
    for n in (24, 48):
        for case, fit in (("conversion", row), ("two_feeds", stable)):
            for wall in ("plug", "neutral", "sink", "source"):
                for temp, strip in [(235.0, 0.0), (300.0, 0.99)]:
                    result = tube(
                        fit,
                        400.0,
                        row["large_load"] / 16,
                        9.4,
                        n=n,
                        wall="neutral" if wall == "plug" else wall,
                        strip=strip,
                        cool=0.5,
                        bore=0.0125,
                        plug=wall == "plug",
                        peak=temp + 273.15,
                    )
                    rows.append(
                        dict(
                            case=case,
                            n=n,
                            wall=wall,
                            peak_c=temp,
                            strip=strip,
                            **result,
                        )
                    )
    table = pl.DataFrame(rows)
    coarse = table.filter(pl.col("n") == 24)
    fine = table.filter(pl.col("n") == 48)
    err = (coarse["exit"] - fine["exit"]).abs().max()
    print("Single-size tube resolution change", err)
    assert err < 0.002
    plug = fine.filter(pl.col("wall") == "plug")
    np.testing.assert_allclose(
        plug["exit"].to_numpy(),
        split[:2].select("cooler", "hotter").to_numpy().ravel(),
        rtol=0,
        atol=2e-6,
    )
    return table
