"""Two dry mass measurements with explicit vapor return during cooling.

The test is a sufficient inequality for independent ideal parcels. The
laminar tube sensitivity lies outside the assumed single-path geometry.
"""

from dataclasses import dataclass, replace

import numpy as np
import polars as pl
from heating import T_REF, T_ROOM
from oracle import finite
from parcel import exchange
from plateau import exposure
from scipy.constants import R
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Limits:
    """Upper bounds except for the terminal long hot duration."""

    diameter: float = 0.03
    temperature: float = 2.0
    error: float = 0.02
    loading: float = 0.55
    log_loss: float = 0.1
    tv: float = 0.03
    gain: float = 0.01
    warm: float = 0.95
    cold: float = 0.5
    hot: float = 7.3
    reference_nm: float = 200
    reference_max: float = T_REF + 2
    split: float = 480.0


DEFAULTS = Limits()
SPLIT = Limits(
    diameter=0.05,
    temperature=5.0,
    loading=1.1,
    log_loss=0.3,
    warm=10.6,
    cold=4.8,
    reference_nm=400,
    reference_max=513.15,
    split=435.15,
)


def evaluate(small, long, limits):
    """Check the rate and gas inequalities before using a mass difference."""
    b = limits
    high, low = T_REF + b.temperature, T_REF - b.temperature
    # Independently required stable seed fraction in the long path is
    # 0.01. Disable if it does not give a positive small-lane floor.
    floor = np.maximum(long - b.error - b.gain, 0.01) - b.tv
    mass = np.maximum(floor, 0.01)
    r = 0.5 * b.reference_nm * (1 - b.diameter) * np.cbrt(mass)
    q = 400 / b.reference_nm * (1 + b.diameter) / (1 - b.diameter)
    d = b.tv / mass
    c = 1 + 2 * d

    def bound(t):
        h = 140000.0 if t > low else 40000.0
        factor = np.exp(
            h / R * (1 / low - 1 / t)
            + 8 * T_ROOM / r * (1 / t - 1 / (high * q * np.cbrt(1 + d)))
        )
        correction = max(
            (t / low) ** 0.75, np.sqrt(high / t) * 4 / (3 * np.cbrt(2) * q)
        )
        return q**2 * 1.05 * c * factor * correction, c * factor

    if not b.split < low <= high or not 0 < b.hot or not 0 < b.loading:
        raise ValueError("Invalid time, loading or temperature range.")
    warm, vapor = bound(b.reference_max)
    cold, _ = bound(b.split)
    required = warm * b.warm + cold * b.cold
    allowable = np.exp(-b.log_loss) / vapor
    valid = (
        (floor >= 0.01)
        & (d <= 1 / 3)
        & (required < b.hot)
        & (b.loading < allowable)
    )
    limit = b.tv + b.gain + 2 * b.error
    return dict(
        floor=floor,
        warm_factor=warm,
        cold_factor=cold,
        required_hot=required,
        max_loading=allowable,
        gas=b.loading / allowable,
        eligible=valid,
        difference=long - small,
        threshold=limit,
        reject=valid & (long - small > limit),
    )


def simulate(row, loading, *, ratio=0.5, wall=0.0, capture=0.0, repeat=False):
    """Apply an instantaneous gas removal before a finite cooling ramp."""
    duration = (0.18, 0.72, 0.9 * ratio)
    result = exchange(
        row["inert"],
        row["saturation"],
        row["alpha"],
        row["rate"],
        loading,
        wall=wall,
        capture=capture,
        diameter=400.0,
        stretch=9.4 / 0.9,
        load_ratio=0.5,
        diff=row["diffusion"],
        molar=row["molar"],
        small_nm=200.0,
        profile=[*exposure(0.9, 0.2), (T_REF, T_ROOM, duration[-1])],
        activation=row["activation"],
    )
    if repeat:
        x = np.array(capture, ndmin=1)
        m, p = finite(
            (
                np.repeat(np.broadcast_to(row["inert"], x.shape), 2),
                row["saturation"],
                row["alpha"],
                row["rate"],
            ),
            np.tile([200.0, 400.0], len(x)),
            np.tile([loading, loading / 2], len(x)),
            np.full(2 * len(x), wall),
            np.repeat(x, 2),
            np.tile([1.0, 9.4 / 0.9], len(x)),
            diffusion=row["diffusion"],
            molar=row["molar"],
            spans=duration,
            activation=row["activation"],
        )
        error = np.maximum(
            abs(result["mass"] - m.reshape(-1, 2)),
            abs(result["product"] - p.reshape(-1, 2)),
        )
        if error.max() > 1e-7:
            raise ValueError(error.max())
        result["error"] = error
    return result


def fit_cooling(number):
    """Match both unstripped conversion predictions by changing f and α."""
    baseline = number.filter(pl.col("multiple") == 1)
    pure, conversion = [
        baseline.filter(pl.col("path") == p).row(0, named=True)
        for p in ("evaporation", "conversion")
    ]
    loading = pure["large_load"] / 8
    target = simulate(conversion, loading)["mass"][0]

    def residual(v):
        adjusted = pure | dict(inert=v[0], alpha=v[1])
        return simulate(adjusted, loading)["mass"][0] - target

    fit = least_squares(
        residual, [0.21, 0.6], bounds=([0.01, 0.01], [0.6, 1.0]), gtol=1e-10
    )
    if not fit.success or np.max(abs(fit.fun)) > 1e-8:
        raise ValueError(fit.message)
    adjusted = pure | dict(inert=fit.x[0], alpha=fit.x[1])
    rows = []
    captures = np.array([0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0])
    for model, run in [
        ("original", pure),
        ("refitted", adjusted),
        ("conversion", conversion),
    ]:
        for ratio, wall in [
            (0.1, 0.0),
            (0.25, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (0.5, 0.1),
        ]:
            outcome = simulate(
                run,
                loading,
                ratio=ratio,
                wall=wall,
                capture=captures,
                repeat=True,
            )
            # Keep the small measurement unstripped in every comparison.
            for j, capture in enumerate(captures):
                small = outcome["mass"][0, 0]
                long = outcome["mass"][j, 1]
                bound = Limits(
                    gain=1 - capture,
                    log_loss=max(0.1, wall * 0.9 * (1 + ratio)),
                    cold=0.5 if ratio <= 0.5 else 1.0,
                    warm=0.95 if ratio <= 0.5 else 1.2,
                )
                # For the .5 and 1.0 ramps times at ≤480 K are 0.417
                # and 0.714 s. Above 480 K they are 0.933 and 1.086 s.
                report = evaluate(small, long, bound)
                if model != "conversion" and report["reject"]:
                    raise ValueError(report)
                rows.append(
                    dict(
                        model=model,
                        ratio=ratio,
                        wall=wall,
                        capture=capture,
                        small=small,
                        long=long,
                        hot_s=outcome["hot"][0, 0],
                        hot_l=outcome["hot"][j, 1],
                        alpha=run["alpha"],
                        inert=run["inert"],
                        gas_removed=outcome["removed"][j, 1],
                        error=outcome["error"].max(),
                        **report,
                    )
                )
    return pl.DataFrame(rows)


def reference_pair(t):
    """Identify the two measurements for the primary detector test."""
    return t.filter(
        (pl.col("model") == "conversion")
        & (pl.col("wall") == 0)
        & (pl.col("ratio") == 0.5)
        & (pl.col("capture") == 0.99)
    ).row(0, named=True)


def stress(t):
    """Vary assumptions without changing either of the measured values."""
    reference = reference_pair(t)
    rows = []
    for label, values in [
        ("temperature", [1, 2, 2.5, 3, 5]),
        ("diameter", [0.02, 0.03, 0.04, 0.05, 0.1]),
        ("tv", [0.01, 0.03, 0.04, 0.05, 0.06, 0.07]),
        ("log_loss", [0.1, 0.2, 0.3, 0.5, 1.0]),
        ("loading", [0.5, 0.55, 0.6, 0.65, 0.7]),
        ("hot", [6.5, 7.0, 7.3, 7.5]),
        ("error", [0.01, 0.02, 0.03, 0.04]),
        ("gain", [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1]),
    ]:
        for value in values:
            b = replace(Limits(), **{label: value})
            if label == "temperature":
                b = replace(b, reference_max=T_REF + value)
            info = evaluate(reference["small"], reference["long"], b)
            rows.append(dict(case=label, value=float(value), **info))
    return pl.DataFrame(rows)


def power(t):
    """Calibrate simultaneous intervals for two independent noisy masses."""
    from itertools import product

    from particula.experimental_design import calibrate_test

    draws = 50000
    gen = np.random.SeedSequence(127851).spawn(3)

    def tail(seed, n):
        small, long = np.random.default_rng(seed).standard_normal((2, n))
        return np.maximum(-small, long)

    cal = tail(gen[0], draws - 1)
    confirm = tail(gen[1], draws)
    random = np.random.default_rng(gen[2]).standard_normal((2, draws))
    cut = calibrate_test(cal, confirm, 1.5 * confirm, alpha=0.05).threshold
    from scipy.special import ndtri

    cut = max(cut, float(ndtri(np.sqrt(0.95))))
    rows = []
    for row in t.filter(
        (pl.col("wall") == 0)
        & (pl.col("ratio") == 0.5)
        & (pl.col("capture") == 0.99)
    ).iter_rows(named=True):
        truth = np.array([row["small"], row["long"]])
        for n in [1, 2, 4, 8, 16, 32]:
            se = 0.02 / np.sqrt(n)
            b = Limits(error=0.005 + cut * se)
            counts, passes = [], []
            for signs in product([-1, 1], repeat=2):
                observed = (truth + 0.005 * np.array(signs))[
                    :, None
                ] + se * random
                info = evaluate(*observed, limits=b)
                counts.append(info["reject"].sum())
                passes.append(info["eligible"].sum())
            rows.append(
                dict(
                    model=row["model"],
                    n=n,
                    draws=draws,
                    cut=cut,
                    missed=(confirm > cut).sum(),
                    half_width=b.error,
                    min_eligible=min(passes),
                    minimum=min(counts),
                    maximum=max(counts),
                )
            )
    return pl.DataFrame(rows)


def classification(t):
    """Stress mass-weighted outlet ratios with unrecognized double charges.

    The smaller and larger radius classes are both allowed the same
    number contamination. Bound the mass fraction of the tail using
    central mobility sizes and the same spherical density. Its mass
    retention may lie anywhere in [0, 1.01]. The assumed vapor control
    must independently hold for the main class in the mixed stream.
    """
    import particula as par
    from scipy.optimize import brentq

    viscosity = par.gas.get_dynamic_viscosity(T_ROOM)
    mean_path = par.gas.get_molecule_mean_free_path(
        temperature=T_ROOM, pressure=101325.0, dynamic_viscosity=viscosity
    )

    def mobility(d):
        r = d * 5e-10
        kn = par.particles.get_knudsen_number(mean_path, r)
        slip = par.particles.get_cunningham_slip_correction(kn)
        return par.particles.get_aerodynamic_mobility(r, slip, viscosity)

    nominal = np.array([200.0, 400.0])
    double = np.array(
        [
            brentq(lambda z, d=d: 2 * mobility(z) - mobility(d), d, 2 * d)
            for d in nominal
        ]
    )
    ratio = (double / nominal) ** 3

    def tail(f):
        return f * ratio / (1 - f + f * ratio)

    pair = reference_pair(t)

    def margin(f):
        e = 0.02 + 1.01 * tail(f).max()
        b = evaluate(pair["small"], pair["long"], Limits(error=e))
        return b["difference"] - b["threshold"]

    boundary = brentq(margin, 0.0, 0.1)
    rows = []
    for fraction in (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, boundary):
        rows.append(
            dict(
                fraction=fraction,
                small_nm=double[0],
                large_nm=double[1],
                tail_s=tail(fraction)[0],
                tail_b=tail(fraction)[1],
                margin=margin(fraction),
                critical_number=boundary,
            )
        )
    return pl.DataFrame(rows)


def trials(b=DEFAULTS, n=512):
    """Search for false rejections at unfavorable boundaries of the null."""
    from challenge import samples, trajectory

    data = samples(n)
    data.saturation[::2] *= 10
    other = replace(
        data,
        amounts=data.amounts * (1 - b.tv / (1 - data.seed)),
        seed=data.seed + b.tv,
        accommodation=data.accommodation / 1.05,
    )
    high, low = T_REF + b.temperature, T_REF - b.temperature
    rows = []
    split = b == SPLIT
    ramp, hold, cool = (1.88, 7.52, 4.7) if split else (0.18, 0.72, 0.45)
    z = b.reference_max
    for loading in (10.0, 1455.0, 10000.0):
        runs = []
        for steps in (480, 960) if split else (120, 240):
            small = trajectory(
                data,
                b.reference_nm * (1 - b.diameter),
                loading,
                steps,
                [
                    (T_ROOM, z, ramp),
                    (z, z, hold),
                    (z, T_ROOM, cool),
                ],
                gas_loss=b.log_loss / (ramp + hold + cool),
            )
            long = trajectory(
                other,
                400 * (1 + b.diameter),
                loading * b.loading,
                steps,
                [
                    (T_ROOM, high if split else low, 0.02),
                    (high if split else low, low, b.hot),
                    (low, T_ROOM, 4.7),
                ],
                strip=0.99,
            )
            runs.append(np.vstack((small, long)))
        s, large = runs[-1]
        # Include the worst signs of mass error for the contrast.
        report = evaluate(s - b.error, large + b.error, limits=b)
        eligible = report["eligible"]
        assert not report["reject"].any()
        rows.append(
            dict(
                experiment="temperature" if split else "size",
                loading=loading,
                n=n,
                eligible=int(eligible.sum()),
                max_difference=(large - s)[eligible].max(),
                max_margin=(large - s - b.tv - b.gain)[eligible].max(),
                refinement=np.max(abs(runs[-1] - runs[0])),
            )
        )
    return pl.DataFrame(rows)
