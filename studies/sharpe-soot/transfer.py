"""Summarize transfer, the post hoc frequency control, and projection bias."""

import numpy as np
import polars as pl
from fields import CUTOFF, ENERGIES, FIELDS, align, gates, load_field, segment
from PIL import Image

from optics import CHAR, RICH, SOOT, index, sphere


def matched_rate(source, out):
    """Repeat segmentation, then vary the hit rate without altering the mask."""
    rows = []
    offsets = []
    for key in FIELDS:
        cube, _, _ = load_field(source, key)
        labels, od, _, _ = segment(align(cube)[0])
        masks, c, r = gates(od, labels)
        m = masks["all"]
        g = dict(zip(ENERGIES, od, strict=True))
        mid = np.mean(
            [g[x] for x in [285.1, 285.25, 285.4, 285.55, 285.7]], axis=0
        )
        for name, num, den in [
            ("simple", r, c),
            ("window", mid - g[278], c),
            (
                "mean-ends",
                mid - np.mean(od[:6], axis=0),
                np.mean(od[-3:], axis=0) - np.mean(od[:6], axis=0),
            ),
        ]:
            ratio = np.full_like(den, -np.inf)
            np.divide(num, den, where=(den > 0) & m, out=ratio)
            for rate in [0.0, 0.10, 0.20, 1397 / 6613, 0.30, 0.5]:
                threshold = (
                    CUTOFF if not rate else np.quantile(ratio[m], 1 - rate)
                )
                flag = ratio >= threshold
                re = flag[masks["rim"]].mean() / flag[masks["inner"]].mean()
                share = c[flag].sum() / c[m].sum()
                rows.append(
                    dict(
                        field=key,
                        screen=name,
                        rate=rate,
                        threshold=threshold,
                        hit=flag[m].mean(),
                        enrichment=re,
                        share=share,
                    )
                )
                if name == "simple" and rate in (0.0, 1397 / 6613):
                    for i in range(1, labels.max() + 1):
                        idx = labels == i
                        pos = np.column_stack(np.nonzero(idx))
                        pos = pos - pos.mean(0)
                        radius = np.linalg.norm(pos, axis=1).max()
                        sel = flag[idx]
                        # Use identical rays for both centres.
                        choices = {"area": np.ones(len(pos)), "jump": c[idx]}
                        delta = {}
                        for kind, weight in choices.items():
                            delta[kind] = (
                                np.linalg.norm(
                                    np.average(
                                        pos[sel], axis=0, weights=weight[sel]
                                    )
                                )
                                / radius
                                if sel.any()
                                else None
                            )
                        offsets.append(
                            dict(
                                field=key,
                                island=i,
                                rate=rate,
                                rays=len(sel),
                                hits=sel.sum(),
                                radius_px=radius,
                                **delta,
                            )
                        )
    pl.DataFrame(rows).write_csv(out / "tail.csv")
    pl.DataFrame(offsets).write_csv(out / "offsets.csv")


def compare_spectra(source, out):
    """Compare archived exports and the published average, Cheng Fig. 2c."""
    t = pl.read_csv(out / "stacklab.csv")
    e = np.array([float(s[3:]) for s in t.columns[2:]])
    y = t.select(t.columns[2:]).to_numpy()
    y = y / y[:, [-1]]
    a = np.array(Image.open(source / "cheng-2.png"))[
        225:820, 882:1627, :3
    ].astype(int)
    ok = (
        (a[:, :, 0] < 100)
        & (a[:, :, 2] - a[:, :, 0] > 90)
        & (a[:, :, 1] > 90)
        & (a[:, :, 2] - a[:, :, 1] > 40)
    )
    j = np.where(ok.any(0))[0]
    v = (
        821.5
        - 225
        - np.nanmedian(
            np.where(ok[:, j], np.arange(len(a))[:, None], np.nan), axis=0
        )
    ) / 298.5
    x = 280 + (j + 882 - 879.5) / 18.7125
    pub = np.interp(e, x, v)
    take = (e >= 280.5) & (e <= 318.2)
    sort = np.sort(y, axis=0)
    # Pointwise extrema of the average over every possible subset of size 67.
    lo, hi = sort[:-4].mean(0), sort[4:].mean(0)
    pl.DataFrame(
        dict(ev=e, used=take, digitized=pub, mean=y.mean(0), lower=lo, upper=hi)
    ).filter("used").write_csv(out / "average.csv")


def regional(data, out):
    """Check the two region selections separately."""
    rows = []
    for name in ["islands", "stacklab"]:
        t = pl.read_csv(data / (name + ".csv"))
        b = (t["od_280"] + t["od_281"] + t["od_282"]) / 3
        c = t["od_320.001"] - t["od_278"]
        q = (t["od_285.4"] - t["od_278"]) / c
        h = t["od_306.778"]
        k = (h - 0.6 * t["od_303"] - 0.4 * t["od_312.445"]) / (h - b)
        for field, obj, a, d, good in zip(
            t["field"],
            t["roi" if name == "stacklab" else "island"],
            q,
            k,
            (c > 0) & (h > b),
            strict=True,
        ):
            rows.append(
                dict(
                    source=name,
                    field=field,
                    obj=obj,
                    q=a,
                    curvature=d,
                    positive=good,
                )
            )
    pl.DataFrame(rows).write_csv(out / "regional.csv")


def decisions(data, out):
    """Apply the fixed optical decisions with a conversion-ratio sensitivity."""
    g = pl.read_csv(data / "gates.csv")
    n = pl.read_csv(data / "noise.csv")
    dec = []
    comparison = []
    for field in g["field"].unique().sort():
        z = {
            r["gate"]: r for r in g.filter(pl.col("field") == field).to_dicts()
        }

        def rate(k, z=z):
            return z[k]["n_pixel"] / z[k]["n"]

        def share(k, z=z):
            return z[k]["jump"] / z["all"]["jump"]

        u = n.filter((pl.col("field") == field) & (pl.col("offset") == 0)).row(
            0, named=True
        )
        comparison.append(
            dict(
                field=field,
                pixels=z["all"]["n"],
                hits=z["pixel"]["n"],
                both=z["both"]["n"],
                islands=z["all"]["regions"],
                flagged=z["region"]["regions"],
                enrichment=rate("rim") / rate("inner"),
                null_joint=u["both"] / u["rate"],
                jump_pixel=share("pixel"),
                jump_region=share("region"),
                curvature=z["pixel"]["excess"] / z["pixel"]["base"],
                cluster=z["cluster"]["excess"] / z["cluster"]["base"],
            )
        )
        for gamma in [1, 2, 3]:
            p = np.array([share("pixel"), share("region")])
            frac = p / (p + gamma * (1 - p))
            for w in [450, 870]:
                for typ, model in [("richland", RICH), ("nanochar", CHAR)]:
                    s, b = (
                        sphere(200, w, np.array([SOOT, index(w, model)]))[0]
                        * 1e14
                    )
                    pred = frac * s + (1 - frac) * b
                    soot = frac * s / pred
                    dec.append(
                        dict(
                            field=field,
                            gamma=gamma,
                            nm=w,
                            kind=typ,
                            ratio=pred[0] / pred[1],
                            pixel=pred[0],
                            region=pred[1],
                            soot_pixel=soot[0],
                            soot_region=soot[1],
                            flip=(soot[0] > 0.5) != (soot[1] > 0.5),
                            cut=gamma * b / (s + gamma * b),
                        )
                    )
    pl.DataFrame(comparison).write_csv(out / "transfer.csv")
    pl.DataFrame(dec).write_csv(out / "optical_score.csv")
