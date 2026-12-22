"""Negative controls for the limited-channel feasibility experiment."""

import numpy as np
import polars as pl
from spectra import FLAMES, library, mixture, normalized, read_panels


def evaluate(data):
    """Include all untagged regions. Their composition is unknown."""
    p = read_panels(data)
    raw = pl.read_csv(data / "bands.csv")
    e = raw["ev"].unique().sort().to_numpy()
    base = np.isin(e, [285.4, 306.778])
    scan = e >= 284.5
    _, lib = library(p, e, None, "library", 0.0)

    def metrics(y, label, field=0, region=0):
        out = dict(
            sample=label, field=field, obj=region, q=y[base][0], g=y[base][1]
        )
        for name, mask in [("two", base), ("scan", scan)]:
            for x in (0.0, 0.2):
                out[f"{name}_{int(100 * x)}"] = mixture(y, lib, mask, share=x)[
                    0
                ]
            for r in (0.0, 0.05):
                out[f"{name}_max_{int(100 * r)}"] = mixture(
                    y, lib, mask, eps=r
                )[0]
        return out

    for (field, region, g), t in raw.group_by(
        "field", "particle", "group", maintain_order=True
    ):
        z = t.sort("ev")["od_sum"].to_numpy()
        yield metrics((z - z[0]) / (z[-1] - z[0]), g, field, region)
    for label in [*FLAMES, 18, 33, 34]:
        y = normalized(p[label], e)
        y[0], y[-1] = 0.0, 1.0
        yield metrics(y, "flame" if label in FLAMES else "Cheng", 0, label)


def alternate(data):
    """Interpolate to nominal 307 eV. No new independent channel is observed."""
    p = read_panels(data)
    sub = pl.read_csv(data / "bands.csv").filter(
        (pl.col("field") == 93) & (pl.col("particle") == 7)
    )

    def read(label, e):
        frame = sub.filter(pl.col("group") == label).sort("ev")
        z = frame["od_sum"].to_numpy()
        return np.interp(e, frame["ev"], (z - z[0]) / (z[-1] - z[0]))

    for a in (285.3, 285.4, 285.5):
        for b in (306.778, 307.0, 307.2):
            e = np.array([278.0, a, b, 320.001])
            y = read("tag", e)
            for mode in ("library", "local"):
                _, lib = library(p, e, read("other", e), mode, 0.0)
                keep = np.array([False, True, True, False])
                yield dict(
                    ev1=a,
                    ev2=b,
                    mode=mode,
                    y1=y[1],
                    y2=y[2],
                    err_0=mixture(y, lib, keep, share=0.0)[0],
                    err_20=mixture(y, lib, keep, share=0.2)[0],
                    upper=mixture(y, lib, keep, eps=0.0)[0],
                )


def run(data, out):
    """Quantify specificity and perturb the energy choice."""
    pl.DataFrame(list(evaluate(data)), infer_schema_length=None).write_csv(
        out / "negative.csv"
    )
    pl.DataFrame(list(alternate(data)), infer_schema_length=None).write_csv(
        out / "alternate.csv"
    )
