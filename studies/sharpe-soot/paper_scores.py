"""Check the journal comparison and test other heated materials."""

from pathlib import Path

import numpy as np
import polars as pl
from spectra import normalized, read_panels

BANDS = np.array([285.4, 288.5, 307.0, 320.0, 301.0, 315.0])
GROUPS = {
    "Hopkins": [1, 2, 3, 4, 5, 8, 9],
    "ACE": [6],
    "wood": [7, 10, 11, 12, 16, 21, 26, 27, 29, 30],
    "smolder": [14, 15, 22, 23],
    "festival": [13, 17, 19, 20],
    "Cheng": [18, 33, 34],
    "Mathai": [24, 28],
    "oil": [25, 31],
    "Ijaz": [32, 35, 36],
    "Tivanski": [37],
}


def index(a, c, g, j):
    """Apply the displayed equation to four normalized optical depths."""
    return (g - c) / (g + c) * g * a / j


def diagnostics(e, h, hpg, dx=0.0, loss=0.0):
    """OD readings, scaling choices and local shoulder. Hold j at 320."""
    a, c, g, j, u, v = np.interp(BANDS + [dx, dx, dx, 0.0, dx, dx], e, h)
    c *= 1 - loss
    si = index(a, c, g, j)
    return dict(
        a=a,
        c=c,
        g=g,
        j=j,
        u=u,
        v=v,
        aromatic=a / j / hpg,
        plotted=si,
        peak=si / h.max(),
        four=si / max(a, c, g, j),
        jump=si / j,
        chord=(g - (8 * u + 6 * v) / 14) / j,
        difference=(g - c) / j,
        ratio=(g - c) / (g + c),
        late=g / j,
    )


def table(folder):
    """Match nonzero markers by rank and leave zero ties unnamed."""
    refs = read_panels(folder)
    marks = pl.read_csv(folder / "fig3.csv").sort("ratio", descending=True)
    palette = pl.read_csv(folder / "palette.csv")
    np.testing.assert_allclose(marks["ratio"], palette["height"], atol=0.005)
    for i, (r, e, v) in refs.items():
        for method in ["fit", "with_dots", "blue"]:
            h = v[method].to_numpy() / r["unit"]
            accepted = np.isfinite(h) & (h >= 0)
            for offset in [-0.3, -0.1, 0.0, 0.1, 0.3]:
                if offset and method != "fit":
                    continue
                hpg = normalized(refs[3], 285.4 + offset)
                for loss in (
                    [0.0, 0.02, 0.05, 0.1, 0.2]
                    if method == "fit" and not offset
                    else [0.0]
                ):
                    d = diagnostics(e[accepted], h[accepted], hpg, offset, loss)
                    source = next(
                        (g for g, p in GROUPS.items() if i in p), "heat"
                    )
                    yield dict(
                        panel=i,
                        material=r["material"],
                        group=r["group"],
                        family=source,
                        temp_c=r["temp_c"],
                        method=method,
                        offset=offset,
                        loss=loss,
                        r_high=(marks["ratio"][i - 1] > 0.3)
                        if i <= 37
                        else None,
                        marked=marks["center_si"][i - 1] if i <= 28 else None,
                        bin=palette["floor"][i - 1] if i <= 37 else None,
                        **d,
                    )


def calibrate(x, y):
    """Fit a single cutoff; break ties by width, then lower endpoint."""
    xx = np.unique(x)
    thresholds = (xx[:-1] + xx[1:]) / 2
    error = np.sum((x[None, :] > thresholds[:, None]) != y, axis=1)
    candidates = np.where(error == error.min())[0]
    k = candidates[np.argmax(np.diff(xx)[candidates])]
    return thresholds[k]


def challenge(t):
    """Hold out whole source groups after seeing the full benchmark."""
    for feature in [
        "aromatic",
        "late",
        "difference",
        "ratio",
        "chord",
        "peak",
        "fixed",
    ]:
        for group in GROUPS:
            train = t.filter(pl.col("family") != group)
            test = t.filter(pl.col("family") == group)
            if feature == "fixed":
                threshold = 0.1
                key = "peak"
            else:
                key = feature
                threshold = calibrate(
                    train[feature].to_numpy(), train["r_high"].to_numpy()
                )
            for r in test.iter_rows(named=True):
                y = r["r_high"]
                hit = r[key] > threshold
                yield dict(
                    feature=feature,
                    source=group,
                    panel=r["panel"],
                    threshold=threshold,
                    value=r[key],
                    reference=y,
                    decision=hit,
                    error=hit != y,
                )


def main(folder):
    """Reconstruct diagnostics on fitted and visible curves."""
    t = pl.DataFrame(list(table(folder)), infer_schema_length=None)
    t.write_csv(folder / "paper_scores.csv")
    ref = t.filter(
        (pl.col("panel") <= 37)
        & (pl.col("offset") == 0)
        & (pl.col("loss") == 0)
        & (pl.col("method") == "fit")
    )
    c = pl.DataFrame(list(challenge(ref)))
    c.write_csv(folder / "group_cutoffs.csv")
    print(
        c.group_by("feature")
        .agg(
            pl.col("error").sum(),
            pl.col("threshold").min(),
            pl.col("threshold").max().alias("max"),
        )
        .sort("feature")
    )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
