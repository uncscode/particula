"""Can the cited peak-pressure recipe reproduce the table inside the ramp?"""

import numpy as np
import polars as pl
from sheridan import R


def summarize(rows):
    """Reduce Dataset S1 to counts. Only formulas with C, H and O enter."""
    entries = []
    conversions = []
    for row in rows:
        if not row.get("B") or row["B"] == "Sample ID":
            continue
        h, log_p, log_c, mass = [float(row[k]) for k in ("Z", "AA", "AB", "J")]
        conversions.append(log_p + np.log10(mass * 1e6 / (R * 298)) - log_c)
        assert abs(log_p + np.log10(mass * 1e6 / (8.314 * 298)) - log_c) < 1e-7
        if "N" in row["E"]:
            assert int(row["H"]) > 0
            continue
        assert int(row.get("H", 0)) == 0
        c, y, z = [int(row[k]) for k in ("F", "G", "I")]
        assert abs(c * 12 + y * 1.007825 + z * 15.994915 - mass) < 0.01
        stoich = c + y / 4 - z / 2
        assert stoich > 0
        entries.append(
            (
                row["B"],
                row["E"],
                int(row["sheet_row"]),
                h,
                log_p,
                np.log10(101325 * 0.21 / stoich),
                float(row["K"]),
            )
        )
    assert (
        len(conversions) == 1548
        and len(entries) == 1418
        and max(map(abs, conversions)) < 0.001
    )
    frame = pl.DataFrame(
        entries, schema="sample formula row h logp ref xi".split(), orient="row"
    )
    lower = (frame["logp"] - frame["ref"]).to_numpy()
    upper = lower + frame["h"].to_numpy() * 1000 / (R * np.log(10)) * (
        1 / 298 - 1 / 623
    )
    assert min(upper - lower) > 0
    # At an optimum for closed intervals at least one endpoint is covered.
    grid = np.unique(np.r_[lower, upper])
    misses = (
        np.searchsorted(np.sort(upper), grid, side="left")
        + len(lower)
        - np.searchsorted(np.sort(lower), grid, side="right")
    )
    best = grid[np.argmin(misses)]
    anchors = frame[[int(np.argmax(lower)), int(np.argmin(upper))]]
    stats = []
    for (name,), block in frame.partition_by("sample", as_dict=True).items():

        def values(field):
            return block[field].to_numpy()

        h, logp, ref = map(values, ("h", "logp", "ref"))

        def delta(top, h_shift=0.0, p_shift=0.0, factor=1.0):
            # Negative margins mean the reference pressure exceeds what
            # the printed H and P298 can reach even at the top of the ramp.
            return (
                logp
                + p_shift
                + (h + h_shift) * 1000 / (R * np.log(10)) * (1 / 298 - 1 / top)
                - ref
                - np.log10(factor)
            )

        margin = delta(623)
        pressure = 10**margin

        def failures(*args):
            return int((delta(*args) < 0).sum())

        def variants(gas, t0=298.0, top=623.0):
            limit = (
                logp + h * 1000 / (gas * np.log(10)) * (1 / t0 - 1 / top) - ref
            )
            return int((limit < 0).sum())

        stats.append(
            dict(
                sample=name,
                n=len(h),
                above_623=failures(623),
                rounded_r=variants(8.314),
                kelvin=variants(R, 298.15),
                kelvin_half=variants(R, 298.15, 623.15),
                above_648=failures(648),
                above_723=failures(723),
                half=failures(623, 0.0, 0.0, 0.5),
                rounding=failures(623, 0.5, 0.05),
                joint=failures(623, 0.5, 0.05, 0.5),
                wide=failures(623, 5.0, 0.05, 0.5),
                diluted=failures(623, 0.0, 0.0, values("xi")),
                cold_xi=int(((logp - ref) > np.log10(values("xi"))).sum()),
                best_constant=10**best,
                outside_best=int(
                    (((logp - ref) > best) | (margin < best)).sum()
                ),
                cold_row=int(values("row")[(logp - ref).argmax()]),
                min_phi=float((10 ** (logp - ref)).max()),
                max_phi=float(pressure.min()),
                limiting_row=int(values("row")[pressure.argmin()]),
            )
        )
    out = pl.DataFrame(stats)
    assert out["outside_best"].sum() == min(misses)
    return {"peak_counts": out, "peak_limits": anchors}


def implied(table):
    """C6H10O5 peak temperatures under three possible pressure conventions."""
    rows = []
    for r in table.iter_rows(named=True):

        def temp(factor):
            ref = 101325 * 0.21 * factor / 6
            return 1 / (
                1 / 298
                - R
                / (r["h_kj_mol"] * 1000)
                * (np.log(ref) - r["log_p"] * np.log(10))
            )

        t = temp(1.0)
        h = r["h_kj_mol"]
        assert (
            abs(
                10 ** r["log_p"] * np.exp(1000 * h / R * (1 / 298 - 1 / t))
                - 3546.375
            )
            < 1e-8
        )
        rows.append(
            dict(
                sample=r["sample"],
                log_p=r["log_p"],
                h=h,
                t_peak=t,
                inv=1000 / t,
                half_phi=temp(0.5),
                xi_phi=temp(r["xi"]),
                max_phi=10 ** r["log_p"]
                * np.exp(1000 * h / R * (1 / 298 - 1 / 623))
                / 3546.375,
                shift10=10000 / (R * np.log(10)) * (1 / 298 - 1 / t),
            )
        )
    return pl.DataFrame(rows)


def visible_maxima(path):
    """Locate the hottest/coldest points near the top of a panel, not each curve.

    x coordinates span 1.8–3.2 in 1000/T. Vertical offsets (native pixels)
    allow for broad tops. Individual trajectories can overlap, so a panel
    band is only evidence about the highest visible signal in that panel.
    """
    from PIL import Image

    rgb = np.array(Image.open(path).convert("RGB"), int)
    assert rgb.shape == (2219, 2101, 3)
    rows = []
    for panel, x0, x1, y0, y1 in (
        ("b", 1064, 1842, 30, 654),
        ("e", 146, 917, 1469, 2089),
    ):
        s = rgb[y0 + 2 : y1 - 2, x0 + 4 : x1 - 4]
        y, x = np.where(
            (s[:, :, 1] > 145) & (s[:, :, 2] < 135) & (np.ptp(s, axis=2) > 100)
        )
        for band in (2, 6, 12, 25):
            kept = x[y <= y.min() + band] + 4
            t = 1000 / (1.8 + 1.4 * kept / (x1 - x0))
            rows.append(
                dict(
                    panel=panel,
                    x0=x0,
                    x1=x1,
                    band=band,
                    peak_y=y0 + 2 + y.min(),
                    xmin=x0 + kept.min(),
                    xmax=x0 + kept.max(),
                    cool=t.min(),
                    hot=t.max(),
                )
            )
    return pl.DataFrame(rows)


def stage_reference(pure):
    """Stratified descriptive series. Printed mass units cancel in the slope."""
    rows = []
    for tag, first, last in (
        ("volume", 3, 7),
        ("concentration", 11, 14),
        ("fixed_ramp", 3, 14),
    ):
        section = pure.slice(first - 1, last - first + 1)
        x = np.log10(section["mass_as_printed_mg"].to_numpy())
        y = section["log_c"].to_numpy()
        rows.append(
            dict(
                group=tag,
                first=first,
                last=last,
                n=len(x),
                slope=np.polyfit(x, y, 1)[0],
                min_log=y.min(),
                max_log=y.max(),
            )
        )
    return pl.DataFrame(rows)


def intervals(data):
    """Propagate broad visible bands conditionally, never replace the worksheet."""
    rows = []
    m = data["mixtures"]
    for source in data["maxima"].iter_rows(named=True):
        names = (
            ("B1", "B2") if source["panel"] == "b" else ("W1a", "W1b", "W1c")
        )
        for name in names:
            r = m.filter(pl.col("sample") == name).row(0, named=True)
            c_ref = 3546.375 * r["mass_Da"] * 1e6 / (R * 298)
            h = r["h_kj_mol"]

            def implied_c(t, dh):
                return c_ref * np.exp(-1000 * (h + dh) / R * (1 / 298 - 1 / t))

            rows.append(
                dict(
                    sample=name,
                    band=source["band"],
                    t_lo=source["cool"],
                    t_hi=source["hot"],
                    c_lo=implied_c(source["hot"], 0),
                    c_hi=implied_c(source["cool"], 0),
                    weak_lo=implied_c(source["hot"], 2),
                    weak_hi=implied_c(source["cool"], -2),
                    t_boundary=1
                    / (1 / 298 - R / 1000 / h * np.log(c_ref / 11)),
                )
            )
    return pl.DataFrame(rows)


def replicate_pixels(path):
    """One witness per color in the B1 triplicates, SI Figure S3."""
    from PIL import Image

    rgb = np.array(Image.open(path).convert("RGB"), int)
    assert rgb.shape == (889, 1109, 3)
    factor = R * 0.001 * np.log(10) / (1 / 298 - 1 / 623)
    rows = []
    for name, col in [
        ("B1_1", [128, 0, 0]),
        ("B1_2", [0, 160, 255]),
        ("B1_3", [148, 220, 40]),
    ]:
        y, x = np.where(np.max(abs(rgb - col), axis=2) < 35)
        select = (y > 289) & (y < 685) & (x > 300) & (x < 845)
        x, y = x[select], y[select]
        a = (757 - y) * 300 / 716.5 + factor * ((x - 177.5) / 35.28 - 14)
        i = int(a.argmin())
        r, g, b = rgb[y[i], x[i]]
        rows.append(dict(series=name, x=x[i], y=y[i], red=r, green=g, blue=b))
    return pl.DataFrame(rows)


def replicate_limits(data):
    """Allow a conservative 16-pixel center error independently on both axes."""
    factor = R * 0.001 * np.log(10) / (1 / 298 - 1 / 623)
    low = factor * np.log10(0.21 * 101325 * 1.0e6 * 9.3 / (R * 298))
    upper = (757 - data["y"] + 16) * 300 / 716.5 + factor * (
        (data["x"] + 16 - 177.5) / 35.28 - 14
    )
    assert upper.max() < low - factor * np.log10(2)
    return data.with_columns(
        upper.alias("a_upper"),
        pl.lit(low).alias("required"),
        pl.lit(factor).alias("slope"),
    )


def oil_reference(source):
    """Can a shared reference multiplier reconcile the oil panel and the ramp?"""
    records = source["oil_inputs"]
    rows = []
    for name in ("B1", "B2"):
        s = records.filter(pl.col("B") == name)
        i = s.filter(pl.col("E") == "C6H10O5").row(0, named=True)
        r = np.log10(
            101325
            * 0.21
            / (
                s["F"].to_numpy()
                + s["G"].to_numpy() / 4
                - s["I"].to_numpy() / 2
            )
        )
        for band in (6, 25):
            t = (
                source["maxima"]
                .filter((pl.col("panel") == "b") & (pl.col("band") == band))[
                    "cool"
                ]
                .item()
            )
            for dh, dp, dt in [
                (0.0, 0.0, 0.0),
                (2.0, 0.05, 2.0),
                (5.0, 0.05, 2.0),
            ]:
                lo = (
                    i["AA"]
                    - dp
                    - np.log10(3546.375)
                    + (i["Z"] - dh)
                    * 1000
                    / R
                    / np.log(10)
                    * (1 / 298 - 1 / (t - dt))
                )
                upper = (
                    s["AA"].to_numpy()
                    + dp
                    - r
                    + (s["Z"].to_numpy() + dh)
                    * 1000
                    / R
                    / np.log(10)
                    * (1 / 298 - 1 / (623 + dt))
                )
                rows.append(
                    dict(
                        sample=name,
                        band=band,
                        delta_h=dh,
                        delta_log=dp,
                        delta_t=dt,
                        min_scale=10**lo,
                        max_scale=10 ** upper.min(),
                        outside=int(np.sum(upper < lo)),
                        limiting_row=s["sheet_row"][int(upper.argmin())],
                    )
                )
    return pl.DataFrame(rows)
