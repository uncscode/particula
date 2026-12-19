"""Separate a capacity limit per dry mass from a claim about activity."""

from math import exp, pi, sqrt

import polars as pl
from native import chamber
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

WATER = 0.01801528
NATURAL = 0.16214
LABEL = 0.16814
RT = 8.31446261815324 * 298.0
SIGMA = 0.03
R0 = 1e-7


def ideal(
    organic,
    c0,
    target,
    rh,
    host=10.0,
    dose=0.05,
    kappa=None,
    diffusivity=1e-5,
    alpha=1.0,
):
    """Host in kg/mol, saturation and dose in µg/m³. Hold water fixed during a pulse."""
    dry_k = c0 * organic / NATURAL

    # Allow empirical water growth while keeping the trace solute ideal.
    if kappa is None:
        kappa = 1.3 * WATER / organic

    def radius(aw):
        return R0 * (1 + kappa * aw / (1 - aw)) ** (1 / 3)

    def kelvin(r, m, rho):
        return exp(2 * SIGMA * m / (RT * rho * r))

    def humidity(aw):
        return aw * kelvin(radius(aw), WATER, 1000.0)

    def apparent(aw):
        w = kappa / 1.3 * aw / (1 - aw)
        return (
            dry_k
            / (1 + w * organic / WATER)
            * kelvin(radius(aw), LABEL, 1300.0)
        )

    critical = brentq(lambda x: apparent(x) - target, 0.0, 0.999)
    aw = brentq(lambda x: humidity(x) - rh, 0.0, 0.999)
    w = kappa / 1.3 * aw / (1 - aw)
    number = 3 * host * 1e-9 / (4 * pi * 1300 * R0**3)
    path = 3 * diffusivity * sqrt(pi * LABEL / (8 * RT))

    def rhs(t, z):
        p, g = z[:2]
        r = R0 * (1 + 1.3 * w + dose * p / host) ** (1 / 3)
        kn = path / r
        rate = (
            4
            * pi
            * diffusivity
            * number
            * r
            * (1 + kn)
            / (1 + (4 / 3) * (0.283 + (1 + kn) / alpha) * kn)
        )
        x = (p * dose / LABEL) / (
            host / organic + host * w / WATER + p * dose / LABEL
        )
        back = c0 * LABEL / NATURAL * kelvin(r, LABEL, 1300.0) * x / dose
        flux = rate * (g - back)
        return flux, -flux - g / 600, p, g

    sol = solve_ivp(
        rhs,
        (0.0, 1200.0),
        (0.0, 1.0, 0.0, 0.0),
        method="DOP853",
        rtol=1e-10,
        atol=1e-13,
    )
    p, g, u, v = sol.y[:, -1]
    assert sol.success and abs(p + g + v / 600 - 1) < 1e-9
    return dict(
        c0=c0,
        kappa=kappa,
        alpha=alpha,
        diffusivity=diffusivity,
        mean_kg_mol=organic,
        rh=rh,
        aw=aw,
        water_per_dry=w,
        growth=radius(aw) / R0,
        planar_dry=dry_k,
        planar=dry_k / (1 + w * organic / WATER),
        effective=apparent(aw),
        score=(u - v) / 1200,
        match_rh=humidity(critical),
        match_water=kappa / 1.3 * critical / (1 - critical),
        match_growth=radius(critical) / R0,
    )


def water_test(source, stock):
    """Compare independent molar dynamics to the native condensation step."""
    rows = []
    for label in ("W1c", "F11"):
        molar = (
            source["host"].filter(pl.col("sample") == label)["mean_mw"].item()
            / 1000.0
        )
        k = (
            10
            ** source["mixtures"]
            .filter(pl.col("sample") == label)["log_c"]
            .item()
        )
        # With equal solvent and tracer molecular masses, ideal mole and
        # mass fractions coincide. Test the original finite-dose calculation.
        expected = ideal(LABEL, k * NATURAL / LABEL, k, 0.0)["score"]
        base = stock.filter(
            (pl.col("molar") == LABEL)
            & (pl.col("dt") == 0.25)
            & (pl.col("k") == k)
        )["score"].item()
        assert abs(expected - base) < 1.0e-4
        for c0 in [11.0, 13.0, 15.0]:
            for rh in [0.0, 0.05, 0.1, 0.3, 0.5, 0.6]:
                result = ideal(molar, c0, k, rh)
                native_score = None
                if c0 == 13 and rh in (0.0, 0.5, 0.6):
                    w = result["water_per_dry"]
                    combined = (1 + w) / (1 / molar + w / WATER)
                    check = chamber(
                        k=c0 * LABEL / NATURAL,
                        dt=1.0,
                        molar=LABEL,
                        solvent=(combined, w),
                    )
                    native_score = check["score"]
                    assert abs(native_score - result["score"]) < 0.0006, (
                        native_score,
                        result,
                    )
                rows.append(
                    dict(
                        sample=label,
                        k=k,
                        dry_mass_reference=expected,
                        native=native_score,
                        **result,
                    )
                )
    return pl.DataFrame(rows)


def growth_stress(source):
    """Apply fresh-smoke hygroscopicity only as a water-content sensitivity."""
    rows = []
    for label in ("W1c", "F11"):
        molar = (
            source["host"].filter(pl.col("sample") == label)["mean_mw"].item()
            / 1000.0
        )
        k = (
            10
            ** source["mixtures"]
            .filter(pl.col("sample") == label)["log_c"]
            .item()
        )
        cases = [("organic", 0.04), ("ideal", None)]
        if label == "W1c":
            for row in source["flame"].iter_rows(named=True):
                cases.append((row["id"], (row["zero_y"] - row["y"]) / 391.0))
        for name, kappa in cases:
            for d, alpha in [(1.0e-5, 1.0), (6.0e-6, 1.0), (6.0e-6, 0.1)]:
                for rh in [0.0, 0.05, 0.5, 0.6]:
                    sample = ideal(
                        molar,
                        13.0,
                        k,
                        rh,
                        kappa=kappa,
                        diffusivity=d,
                        alpha=alpha,
                    )
                    rows.append(dict(sample=label, case=name, **sample))
    return pl.DataFrame(rows)


def capacity_design(stock):
    """Test an upper bound on solvent moles, with fixed run and shared errors.

    The analytical curve uses normal errors with a known covariance.
    Independent channel draws test its end points. n=None means infinitely
    many preparations sharing one calibration. No material was fitted.
    """
    from math import hypot
    from statistics import NormalDist

    import numpy as np

    normal = NormalDist()
    z = normal.inv_cdf(0.96)
    rows = []
    for label, concentration in (("W1c", 10**0.68), ("F11", 10**0.72)):
        state = stock.filter(
            (pl.col("molar") == LABEL)
            & (pl.col("dt") == 0.25)
            & (pl.col("k") == concentration)
        ).row(0, named=True)
        for name, c in [
            ("effective", 1.0),
            ("dry", NATURAL / 0.145),
            ("solvent", NATURAL * (1 / 0.145 + 0.007 / WATER)),
            ("lighter", NATURAL * (1 / 0.140 + 0.007 / WATER)),
            ("heavier", NATURAL * (1 / 0.160 + 0.007 / WATER)),
            *[("curve", float(x)) for x in np.linspace(1.0, 1.3, 61)],
        ]:
            signal = state["p"] - c * state["g"]
            scale = hypot(1 + c, c)
            limit = (signal - 0.06) / (scale * (z + normal.inv_cdf(0.8)))
            for count in (16, None):
                sd = scale * hypot(0.01, 0.05 / count**0.5 if count else 0.0)
                threshold = 0.03 + sd * z
                power = normal.cdf((signal - 0.03 - threshold) / sd)
                empirical = None
                seed = None
                if name in ("effective", "solvent"):
                    seed = 482342 + len(rows)
                    rng = np.random.default_rng(seed)
                    e = rng.normal(0, 0.01, (30000, 2))
                    if count:
                        e += rng.normal(0, 0.05 / count**0.5, e.shape)
                    noise = (1 + c) * e[:, 0] - c * e[:, 1]
                    empirical = float(
                        np.mean(signal - 0.03 + noise > threshold)
                    )
                    assert abs(empirical - power) < 0.012
                rows.append(
                    dict(
                        sample=label,
                        case=name,
                        n=count,
                        cap=c,
                        signal=signal,
                        threshold=threshold,
                        power=power,
                        sd_channel_limit=limit,
                        seed=seed,
                        mc=empirical,
                    )
                )
    return pl.DataFrame(rows, infer_schema_length=None)
