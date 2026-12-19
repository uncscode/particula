"""Challenge the two-size comparison, then split one size between heaters."""

import numpy as np
import polars as pl
from cooled import SPLIT, evaluate, simulate
from heating import T_ROOM
from oracle import finite
from parcel import exchange
from scipy.optimize import least_squares


def composition(row, inlet):
    """Fit both stable fractions and a shared accommodation with k=0."""
    t = simulate(row, inlet, capture=[0.0, 0.99])["mass"]
    target = t[[0, 0, 1], [0, 1, 1]]

    def predictions(v, verify=False):
        small, large, alpha = v
        adjusted = row | dict(
            rate=0.0, alpha=alpha, inert=[small, large, large]
        )
        m = simulate(adjusted, inlet, capture=[0.0, 0.0, 0.99], repeat=verify)[
            "mass"
        ]
        return m[[0, 1, 2], [0, 1, 1]]

    fits = []
    for shift in [0.0, 0.02]:
        actual = target + np.array([shift, -shift, -shift])
        fit = least_squares(
            lambda v, actual=actual: predictions(v) - actual,
            [actual[0], actual[1], 0.01],
            bounds=([0.05, 0.05, 0.0001], [0.8, 0.8, 1.0]),
            gtol=1e-12,
        )
        fitted = predictions(fit.x, verify=True)
        np.testing.assert_allclose(fitted, actual, rtol=0, atol=1e-8)
        f, h, alpha = fit.x
        fits.append(
            dict(
                shift=shift,
                small_inert=f,
                large_inert=h,
                alpha=alpha,
                tv=h - f,
                small=fitted[0],
                large=fitted[1],
                stripped=fitted[2],
            )
        )
    return pl.DataFrame(fits)


def scan(number):
    """Explore temperatures, then compare the selected 235 and 300 °C runs."""
    ref = number.filter(
        (pl.col("path") == "conversion")
        & (pl.col("wall") == 0)
        & (pl.col("multiple") == 1)
        & ~pl.col("equal_mass")
    ).row(0, named=True)
    load = ref["large_load"] / 16
    fits = composition(ref, 2 * load)
    match = fits.row(0, named=True)
    f, k, e = ref["inert"], ref["rate"], ref["activation"]
    recipes = [
        ("conversion", f, 0.01, k, e, 1.0),
        ("two_feeds", match["large_inert"], match["alpha"], 0.0, e, 1.0),
        ("yield_80", f, 0.01, k, e, 0.8),
        ("yield_60", f, 0.01, k, e, 0.6),
        ("rate_half", f, 0.01, k / 2, e, 1.0),
        ("rate_double", f, 0.01, k * 2, e, 1.0),
        ("equal_energy", f, 0.01, k, 1e5, 1.0),
        ("energy_120", f, 0.01, k, 12e4, 1.0),
    ]
    rows = []
    for celsius in [
        200,
        215,
        225,
        235,
        240,
        245,
        250,
        255,
        265,
        280,
        300,
        320,
        340,
    ]:
        peak = celsius + 273.15
        for case, seed, alpha, rate, energy, retained in recipes:
            if case not in ("conversion", "two_feeds") and celsius not in (
                235,
                300,
            ):
                continue
            result = exchange(
                seed,
                400.0,
                alpha,
                rate,
                load,
                capture=[0.0, 0.99],
                diameter=400.0,
                small_nm=400.0,
                stretch=1.0,
                load_ratio=1.0,
                profile=[
                    (T_ROOM, peak, 1.88),
                    (peak, peak, 7.52),
                    (peak, T_ROOM, 4.7),
                ],
                activation=energy,
                retained=retained,
            )
            for j, strip in enumerate((0.0, 0.99)):
                rows.append(
                    dict(
                        case=case,
                        peak_c=celsius,
                        retained=retained,
                        alpha=alpha,
                        activation=energy,
                        inert=seed,
                        rate=rate,
                        strip=strip,
                        hot=result["hot"][j, 0],
                        mass=result["mass"][j, 0],
                        product=result["product"][j, 0],
                        vapor=result["vapor"][j, 0],
                        export=result["removed"][j, 0],
                    )
                )
    t = pl.DataFrame(rows)
    n = t.height
    mass, product = finite(
        (
            t["inert"].to_numpy(),
            400.0,
            t["alpha"].to_numpy(),
            t["rate"].to_numpy(),
        ),
        np.full(n, 400.0),
        np.full(n, load),
        np.zeros(n),
        t["strip"].to_numpy(),
        np.full(n, 9.4 / 0.9),
        spans=(0.18, 0.72, 0.45),
        activation=t["activation"].to_numpy(),
        peak=t["peak_c"].to_numpy() + 273.15,
        retained=t["retained"].to_numpy(),
    )
    error = np.maximum(
        abs(mass - t["mass"].to_numpy()), abs(product - t["product"].to_numpy())
    )
    if error.max() > 1e-7:
        raise ValueError(error.max())
    pairs = []
    for model, *_ in recipes:
        cases = t.filter(pl.col("case") == model)
        a = cases.filter((pl.col("peak_c") == 235) & (pl.col("strip") == 0))[
            "mass"
        ].item()
        b = cases.filter((pl.col("peak_c") == 300) & (pl.col("strip") == 0.99))[
            "mass"
        ].item()
        pairs.append(
            dict(case=model, cooler=a, hotter=b, **evaluate(a, b, SPLIT))
        )
    return dict(
        composition=fits,
        temperature=t.with_columns(pl.Series("ode_error", error)),
        split=pl.DataFrame(pairs),
    )
