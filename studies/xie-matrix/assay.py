"""Audit the heated-deposit anchors against Xie et al. Fig. 2 and Table S2."""

from pathlib import Path

import numpy as np
import polars as pl
from sheridan import R, scale

# Visual centers of Fig. 2A stars and the pure green point, from the
# 2103 x 919 embedded RGB image on PDF page 3, zero-based from top left.
CENTERS = pl.DataFrame(
    {
        "sample": "B1 B2 W1a W1b W1c F1a F1b W11 W12 W13 F11 F12 F13 pure".split(),
        "x": [
            644,
            623,
            461,
            587,
            525,
            601,
            611,
            664,
            589,
            551,
            527,
            627,
            657,
            759,
        ],
        "y": [
            365,
            350,
            258,
            346,
            296,
            399,
            365,
            472,
            375,
            418,
            355,
            445,
            493,
            372,
        ],
    }
)
# Right panel. Bottommost ink in y=75..779. The plot border is excluded.
# Keep a short strip around 298 K, plus points spanning the rest of panel B.
EDGE = pl.DataFrame(
    {
        "x": [
            1288,
            1324,
            1351,
            1352,
            1353,
            1354,
            1355,
            1360,
            1396,
            1432,
            1504,
            1575,
            1719,
            1898,
        ],
        "bottom_ink": [
            717,
            678,
            651,
            650,
            649,
            648,
            647,
            642,
            609,
            577,
            521,
            478,
            413,
            349,
        ],
        "bottom_color": [
            716,
            677,
            650,
            649,
            648,
            647,
            646,
            641,
            608,
            576,
            518,
            475,
            412,
            349,
        ],
    }
)


def check_raster(path: Path):
    """Optional extraction audit using pdfimages -f 3 -l 3 -png output."""
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB"))
    assert rgb.shape == (919, 2103, 3)
    for x, y, colour in EDGE.iter_rows():
        strip = rgb[75:780, x]
        ink = strip.min(axis=1) < 220
        assert np.flatnonzero(ink)[-1] + 75 == y
        assert (
            np.flatnonzero(ink & (np.ptp(strip, axis=1) >= 130))[-1] + 75
            == colour
        )


def audit(inputs):
    """All estimates below are diagnostic only. Do not refit the workbook."""
    reference = inputs["reference"]
    df = inputs["mixtures"]
    matches = pl.concat(
        [
            df.select("sample", "log_c", "h_kj_mol"),
            pl.DataFrame(
                {"sample": ["pure"], "log_c": [4.07], "h_kj_mol": [86.7]}
            ),
        ]
    )
    centers = (
        inputs["fig2a"]
        .join(matches, on="sample", validate="1:1")
        .with_columns(
            (-5 + (pl.col("x") - 132) * 13 / 898).alias("from_x"),
            ((793 - pl.col("y")) * 150 / 729).alias("from_y"),
        )
    )
    assert centers.height == 14
    assert (centers["from_x"] - centers["log_c"]).abs().max() < 0.06
    assert (centers["from_y"] - centers["h_kj_mol"]).abs().max() < 1

    def curves(t):
        return matches["log_c"].to_numpy() + np.log10(
            scale(t, matches["h_kj_mol"].to_numpy())
        )

    points = []
    for x, y, col in inputs["fig2b"].iter_rows():
        t = 250 + (x - 1180.5) * 250 / 897.5
        a = curves(t)
        points.append(
            dict(
                x=x,
                y=y,
                y_color=col,
                t_k=t,
                bottom=(671.5 - y) * 12 / 724,
                color=(671.5 - col) * 12 / 724,
                calculated=a.min(),
                sample=matches["sample"][int(a.argmin())],
            )
        )
    lines = pl.concat(
        [
            matches.with_columns(
                pl.lit(t).alias("t_k"), pl.Series("log_c_t", curves(t))
            )
            for t in range(250, 501, 2)
        ]
    )
    # Only compare the same 70 K/min protocol for the second calculation.
    regress = []
    for name, pure in [
        ("all", reference),
        ("70", reference.filter(pl.col("ramp_k_min") == 70)),
    ]:
        x = pure["log_c"].to_numpy()
        h = pure["h_kj_mol"].to_numpy()
        regress.append(
            dict(
                series=name,
                n=len(x),
                mean_log_c=x.mean(),
                sd_log_c=x.std(ddof=1),
                mean_h=h.mean(),
                sd_h=h.std(ddof=1),
                slope=np.polyfit(x, h, 1)[0],
                corr=np.corrcoef(x, h)[0, 1],
            )
        )
    # The common temperature at which extrapolation most compresses scatter
    # in log P. No claim that the fitted parameters are independent.
    diagnostics = []
    for name, series in [("pure", reference), ("mixtures", df)]:
        for t in (298.0, 350.0, 400.0, 450.0, 500.0, 550.0):
            u = series["log_c"].to_numpy() + np.log10(
                scale(t, series["h_kj_mol"].to_numpy())
            )
            diagnostics.append(
                dict(
                    group=name,
                    t_k=t,
                    mean=u.mean(),
                    sd=u.std(ddof=1),
                    span=np.ptp(u),
                )
            )
    return {
        "panel_a": centers,
        "panel_b": pl.DataFrame(points),
        "assay_lines": lines,
        "protocol": pl.DataFrame(regress),
        "assay_spread": pl.DataFrame(diagnostics),
    }


def temperature_crossing(c1, h1, c2, h2):
    """Temperature (K) where two thermodynamic extrapolations meet."""
    return 1 / (1 / 298 - R * np.log(c2 / c1) / (1000 * (h1 - h2)))


def sample_colors(path):
    """Extract sparse numerical observations for four keyed lines.

    The color selection is independent of the expected enthalpy and log C*.
    Avoid the legend on the right. Omit ambiguous multi-line detections.
    """
    from collections import Counter

    from PIL import Image

    check_raster(path)
    rgb = np.asarray(Image.open(path).convert("RGB"), int)
    rows = []
    for label, j in (
        ("W1a", 8),
        ("W1b", 9),
        ("W1c", 10),
        ("F11", 5),
        ("W11", 11),
        ("W13", 13),
    ):
        top = 373 + round(29.5 * j)
        strip = rgb[top : top + 15, 1910:1938].reshape(-1, 3)
        color = Counter(tuple(v) for v in strip if np.ptp(v) > 100).most_common(
            1
        )[0][0]
        for x in range(1190, 1899, 7):
            d = np.max(abs(rgb[73:788, x] - color), axis=1)
            for tol in (3, 12, 20):
                ys = np.flatnonzero(d <= tol) + 73
                if len(ys) and np.ptp(ys) <= 6:
                    rows.append(
                        dict(
                            sample=label,
                            tolerance=tol,
                            x=x,
                            y=ys.mean(),
                            red=color[0],
                            green=color[1],
                            blue=color[2],
                            count=len(ys),
                        )
                    )
    return pl.DataFrame(rows)


def line_fits(obs, reference):
    """Robust, decimated digitization. Intercepts are apparent mass at 298 K."""
    rows = []
    for (label, tol), pts in obs.partition_by(
        ["sample", "tolerance"], as_dict=True
    ).items():
        t = 250 + (pts["x"].to_numpy() - 1180.5) * 250 / 897.5
        y = (671.5 - pts["y"].to_numpy()) * 12 / 724
        u = 1000 / R / np.log(10) * (1 / 298 - 1 / t)
        v = y + np.log10(t / 298)
        log_c = reference.filter(pl.col("sample") == label)["log_c"].item()
        for upper in [350, 450]:
            mask = t <= upper
            # Median of all pair slopes separated by at least 35 K.
            i, j = np.where(
                (t[:, None] - t[None, :] > 35) & mask[:, None] & mask[None, :]
            )
            if len(i) < 10:
                continue
            h = np.median((v[i] - v[j]) / (u[i] - u[j]))
            intercept = np.median((v - h * u)[mask])
            resid = abs((v - h * u)[mask] - intercept)
            rows.append(
                dict(
                    sample=label,
                    tolerance=tol,
                    upper_k=upper,
                    count=int(mask.sum()),
                    pairs=len(i),
                    h_fit=h,
                    log_fit=intercept,
                    median_error=np.median(resid),
                    within_005=int((resid <= 0.05).sum()),
                    table_log=log_c,
                    delta=intercept - log_c,
                )
            )
    return pl.DataFrame(rows)
