"""Reconstruct the Sheridan temperature contrast and test transfer conventions."""

import numpy as np
import polars as pl
from scipy.optimize import brentq

R = 8.3145
# Pagonis et al. Fig. 3B. Native image 1422 x 725, top-left origin.
# Blue diamonds, dotted 13 line, solid 0.6 line. Interpolate partially
# obscured lines from adjacent segments. Allow two pixels in each ordinate.
FIG3 = pl.DataFrame(
    {
        "x_px": [942, 1048, 1158, 1264, 1371],
        "observation_px": [462, 469, 481, 503, 510],
        "may_px": [462, 467, 480, 495, 510],
        "td_px": [462, 462, 463, 464, 465],
    }
).with_columns(
    (285 + (pl.col("x_px") - 943) * 15 / 400).alias("t_k"),
    *[
        ((615 - pl.col(k + "_px")) * 0.03 / (615 - 466)).alias(k + "_g_g")
        for k in ("observation", "may", "td")
    ],
)


def scale(t, h):
    """Dimensionless saturation mass concentration ratio, Xie S1–S2."""
    return (298 / t) * np.exp(h * 1000 / R * (1 / 298 - 1 / t))


def cases(x):
    """C* in micrograms per cubic meter at 298 K, enthalpy in kJ/mol."""
    for row in x.iter_rows(named=True):
        c = 10 ** row["log_c"]
        for kind, k in (
            ("absolute", c),
            ("relative", 13 * c / 10**4.07),
            ("divided_by_xi", 13 * c / 10**4.07 / row["xi"]),
        ):
            yield kind, row["sample"], k, row["h_kj_mol"]
    for name, k in (
        ("liquid", 13.0),
        ("spruce", 10**1.8),
        ("airborne_td", 0.6),
        ("one_decade", 1.3),
    ):
        yield "comparator", name, k, 101.0


def temperature_bins(
    data,
    width=60,
    offset=0,
    lag=0,
    alternate=False,
    omit=None,
    common=False,
    control_lag=0,
):
    """Subtract a linear background and take ratios of sums on matched seconds."""
    t = data["Time_Start"].to_numpy()
    assert np.all(np.diff(t) == 1)
    air = data["Static_Air_Temp"].to_numpy() + 273.15
    pressure = data["Static_Pressure"].to_numpy()
    oa = data["OA_PM1_AMS"].to_numpy() * 273 / air * pressure / 1013
    fire = data["fire_id"].to_numpy() == 13
    a, b = t[fire].min(), t[fire].max() + 1
    assert (a, b) == (92329, 92908)
    pre = (t >= a - width) & (t < a)
    post = (t >= b) & (t < b + width)
    assert pre.sum() == post.sum() == width

    def delta(field, shift=0):
        v = np.roll(data[field].to_numpy(), shift)
        return v - np.interp(
            t,
            [t[pre].mean(), t[post].mean()],
            [np.nanmean(v[pre]), np.nanmean(v[post])],
        )

    co = delta("CO_DACOM") * 28.01 / 22.414
    sugar = delta("C6H10O5", lag)
    signals = {
        key: delta(key, control_lag)
        for key in (
            "OA_PM1_AMS",
            "BC_mass_90_550_nm",
            "CH3CN_NOAAUIOPTR",
            "C2H6_CAMS",
        )
    }
    precision = data["C6H10O5_prec"].to_numpy()
    rows = []
    for center in np.arange(285, 302, 4):
        selected = (
            fire
            & (t >= 92400)
            & (t < 92760)
            & (air >= center + offset - 2)
            & (air < center + offset + 2)
        )
        valid = selected & np.isfinite(sugar + oa + co) & (co > 0) & (oa > 0)
        if common:
            for signal in signals.values():
                valid &= np.isfinite(signal)
        if omit is not None:
            valid &= (t < omit) | (t >= omit + 15)
        assert valid.sum() > 15

        def ratio(v):
            ok = valid & np.isfinite(v)
            if not ok.any():
                return None
            if alternate:
                return (v[ok] / co[ok]).mean()
            return v[ok].sum() / co[ok].sum()

        rows.append(
            dict(
                bin_k=int(center),
                eligible=int(selected.sum()),
                n=int(valid.sum()),
                first_s=int(t[valid].min()),
                last_s=int(t[valid].max()),
                t_k=air[valid].mean(),
                pressure_hpa=pressure[valid].mean(),
                rh_pct=data["Relative_Humidity"].to_numpy()[valid].mean(),
                oa_ug_m3=oa[valid].mean(),
                co_excess_ug_sm3=co[valid].mean(),
                signal_excess_ug_sm3=sugar[valid].mean(),
                nemr_g_g=ratio(sugar),
                count_se_g_g=np.sqrt(np.sum(precision[valid] ** 2))
                / co[valid].sum(),
                oa_g_g=ratio(signals["OA_PM1_AMS"]),
                bc_g_g=ratio(signals["BC_mass_90_550_nm"]) / 1000,
                ch3cn_ppb_ppb=ratio(signals["CH3CN_NOAAUIOPTR"])
                * 28.01
                / 22.414,
                ethane_ppb_ppb=ratio(signals["C2H6_CAMS"])
                * 28.01
                / 22.414
                / 1000,
            )
        )
    return pl.DataFrame(rows)


def response(bins, c, h, oa_factor=1):
    t = bins["t_k"].to_numpy()
    oa = bins["oa_ug_m3"].to_numpy() * oa_factor
    return 1 / (1 + c * scale(t, h) / oa)


def simultaneous(data, x):
    """Compare like-for-like temperature contrasts on a common sample mask."""
    rows = []
    for shift in (-2, -1, 0, 1, 2):
        for lag in (-2, -1, 0, 1, 2):
            b = temperature_bins(data, lag=shift, common=True, control_lag=lag)
            ratio = min(
                f[-1] / f[0]
                for rule, _, k, h in cases(x)
                if rule == "relative"
                for f in [response(b, k, h)]
            )

            def contrast(key):
                return b[key][-1] / b[key][0]

            raw = contrast("nemr_g_g")
            row = dict(
                sugar_lag=shift,
                other_lag=lag,
                n_cold=b["n"][0],
                n_warm=b["n"][-1],
                sugar=raw,
                relative_floor=ratio,
                required=raw / ratio,
            )
            for name, key in (
                ("bc", "bc_g_g"),
                ("acn", "ch3cn_ppb_ppb"),
                ("ethane", "ethane_ppb_ppb"),
                ("oa", "oa_g_g"),
            ):
                row[name] = contrast(key)
                row["normalized_" + name] = raw / row[name]
            rows.append(row)
    return pl.DataFrame(rows)


def analyze(inputs):
    d = inputs["sheridan"]
    x = inputs["mixtures"]
    ref = inputs["reference"]
    bins = temperature_bins(d)
    o = bins["nemr_g_g"].to_numpy()
    assert (
        np.max(
            np.abs(o - inputs["sheridan_image"]["observation_g_g"].to_numpy())
        )
        < 0.0006
    )
    models = []
    for kind, name, c, h in cases(x):
        f = response(bins, c, h)
        for j, (temp, part) in enumerate(zip(bins["bin_k"], f, strict=True)):
            pred = o[0] * part / f[0]
            models.append(
                dict(
                    rule=kind,
                    sample=name,
                    c_298=c,
                    h_kj_mol=h,
                    bin_k=temp,
                    particle_fraction=part,
                    ratio=part / f[0],
                    predicted_g_g=pred,
                    required_factor=o[j] / pred,
                    abs_error_ratio=abs(part / f[0] - o[j] / o[0]),
                )
            )

    variants = {
        "base": {},
        "bg30": {"width": 30},
        "bg90": {"width": 90},
        "mean_of_ratios": {"alternate": True},
        **{f"offset_{i}": {"offset": i} for i in [-1, 1]},
        **{f"lag_{i}": {"lag": i} for i in [-2, -1, 1, 2]},
        **{f"omit_{i}": {"omit": i} for i in range(92460, 92760, 15)},
    }
    sensitivity = []
    for name, params in variants.items():
        b = temperature_bins(d, **params)
        y = b["nemr_g_g"].to_numpy()
        ratio = y[-1] / y[0]
        for h in [62, 86.7, 101, 110, 125] if name == "base" else [101]:
            for m in [0.62, 1, 1.38] if name == "base" else [1]:

                def r(k, enthalpy):
                    f = response(b, k, enthalpy, m)
                    return f[-1] / f[0]

                # Back-calculate the effective C* needed for this contrast only.
                inferred = brentq(lambda k: r(k, h) - ratio, 0, 1e5)
                sensitivity.append(
                    dict(
                        case=name,
                        h_kj_mol=h,
                        oa_scale=m,
                        observed=ratio,
                        inferred_c=inferred,
                        liquid=r(13, h),
                        spruce=r(10**1.8, h),
                        min_ratio=min(
                            r(c, h)
                            for k, _, c, _ in cases(x)
                            if k == "relative"
                        ),
                    )
                )
    stress = []
    for pure in [*ref["log_c"], 4.07]:
        for liquid in (11.0, 13.0, 15.0):
            for m in (0.62, 1.0, 1.38):
                for row in x.iter_rows(named=True):
                    for h in (row["h_kj_mol"], 62.0, 101.0, 125.0):
                        c = liquid * 10 ** (row["log_c"] - pure)
                        f = response(bins, c, h, m)
                        stress.append(
                            (pure, liquid, m, row["sample"], c, h, f[-1] / f[0])
                        )
    stress = pl.DataFrame(
        stress,
        schema="pure_log_c liquid_c oa_scale sample c_298 h_kj_mol ratio".split(),
        orient="row",
    )
    stats = []
    for name, u, v in [
        ("pure", ref["log_c"], ref["h_kj_mol"]),
        (
            "abundance",
            np.log10(x["xi"].to_numpy()),
            x["log_c"].to_numpy() - 4.07,
        ),
    ]:
        u, v = np.asarray(u), np.asarray(v)
        slopes = [
            np.polyfit(np.delete(u, i), np.delete(v, i), 1)[0]
            for i in range(len(u))
        ]
        slope, intercept = np.polyfit(u, v, 1)
        stats.append(
            dict(
                test=name,
                n=len(u),
                slope=slope,
                intercept=intercept,
                r=np.corrcoef(u, v)[0, 1],
                loo_min=min(slopes),
                loo_max=max(slopes),
            )
        )
    return {
        "sheridan_bins": bins,
        "field_models": pl.DataFrame(models),
        "field_sensitivity": pl.DataFrame(sensitivity),
        "matched_descent": simultaneous(d, x),
        "assay_checks": pl.DataFrame(stats),
        "stress_extrema": pl.concat(
            [stress.sort("ratio").head(1), stress.sort("ratio").tail(1)]
        ),
    }
