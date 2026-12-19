"""A reversible surface excess can imitate lowered bulk volatility."""

import numpy as np
import polars as pl
from controls import chamber_score
from exposure import integrated
from matrix import Host
from scipy.constants import Avogadro
from scipy.stats import norm


def challenge(x):
    """Size test. Linear surface sites, rapid internal equilibration, no curvature."""
    rows = []
    for name in ["W1a", "W1c", "F11"]:
        k = 10 ** x.filter(pl.col("sample") == name)["log_c"].item()
        mass = 10.0
        dose = 50e-12  # kg/m³
        for size in (100.0, 200.0, 400.0):
            area = 6 * mass * 1e-9 / (1300 * size * 1e-9)  # m²/m³
            capacity = mass * (1 / k - 1 / 13) * 200 / size
            alt = 1 / (1 / 13 + capacity / mass)
            # Number of sites if molecules have a 0.35 nm footprint radius.
            monolayer = area / (np.pi * (0.35e-9) ** 2) * 0.16814 / Avogadro
            for time in (1200.0, 3600.0, 7200.0):
                for wall in (0.0, 10.0):
                    for model, c in [("bulk", k), ("surface", alt)]:
                        host = Host(c)
                        p, g, _ = integrated(
                            host, time, mass=mass, loss_min=wall, diameter=size
                        )
                        clamp, _ = chamber_score(
                            host, mass, size, time - 300.0, time
                        )
                        # For d=400 only, an upper bound on specific capacity
                        # at 200 nm also bounds a K_bulk>=11 surface model.
                        cap = (
                            11 * (0.5 / 11 + 0.5 * 1.1 / k)
                            if size == 400
                            else None
                        )
                        if size == 400:
                            s = p - cap * g
                            sd = np.hypot(1 + cap, cap) * np.hypot(
                                0.01, 0.05 / 4
                            )
                            prob = norm.cdf((s - 0.06) / sd - norm.isf(0.04))
                        rows.append(
                            dict(
                                sample=name,
                                model=model,
                                diameter=size,
                                time=time,
                                loss_min=wall,
                                k=c,
                                area=area,
                                phase_ratio=mass / c,
                                max_pulse_cover=dose / monolayer,
                                surface_cover=capacity * dose / monolayer
                                if model == "surface"
                                else 0.0,
                                p=p,
                                g=g,
                                area_ratio=p / g,
                                clamp=clamp,
                                ceiling=cap,
                                score=s if cap is not None else None,
                                conditional_power=prob
                                if cap is not None
                                else None,
                            )
                        )
    out = pl.DataFrame(rows, infer_schema_length=None)
    a = out.filter((pl.col("diameter") == 200) & (pl.col("model") == "bulk"))
    b = out.filter((pl.col("diameter") == 200) & (pl.col("model") == "surface"))
    assert np.allclose(a["p"], b["p"]) and np.allclose(a["g"], b["g"])
    return out


def saturation(x):
    """Finite sites in rapid local equilibrium with the bulk, common gas flux.

    The equilibrium gas concentration z is normalized by the dose as are P
    and G. Integrate z to avoid numerically inverting the Langmuir isotherm.
    """
    from matrix import conductance
    from scipy.integrate import solve_ivp

    rows = []
    for sample in ("W1c", "W1a", "F11"):
        k = 10 ** x.filter(pl.col("sample") == sample)["log_c"].item()
        for size in (100.0, 200.0, 400.0):
            area = 6 * 10e-9 / (1300 * size * 1e-9)
            cs = 10 * (1 / k - 1 / 13) * 200 / size
            cb = 10 / 13
            k_g = conductance(10.0, size)
            ref = integrated(
                Host(10 / (cs + cb)), 1200.0, mass=10.0, diameter=size
            )
            for dose in (5.0, 50.0, 100.0):
                for available in (0.1, 1.0):
                    cap = (
                        area
                        * available
                        / (np.pi * (0.35e-9) ** 2)
                        * 0.16814
                        / Avogadro
                        / (dose * 1e-12)
                    )

                    def rhs(_, y):
                        z, g = y[:2]
                        denom = 1 + cs * z / cap
                        flux = k_g * (g - z)
                        return [
                            flux / (cb + cs / denom**2),
                            -flux - g / 600,
                            cb * z + cs * z / denom,
                            g,
                        ]

                    sol = solve_ivp(
                        rhs,
                        (0.0, 1200.0),
                        [0.0, 1.0, 0.0, 0.0],
                        method="DOP853",
                        atol=1e-12,
                        rtol=1e-10,
                        max_step=5.0,
                    )
                    z, g, pint, gint = sol.y[:, -1]
                    p = cb * z + cs * z / (1 + cs * z / cap)
                    assert sol.success and abs(p + g + gint / 600 - 1) < 1e-9
                    rows.append(
                        dict(
                            sample=sample,
                            size=size,
                            dose=dose,
                            available=available,
                            site_cap_ng=cap * dose,
                            max_cover=1 - 1 / (1 + cs * sol.y[0].max() / cap),
                            area_ratio=pint / gint,
                            score=(pint - gint) / 1200,
                            linear=ref[0] - ref[1],
                        )
                    )
    return pl.DataFrame(rows)
