"""Additional tests of two candidate discriminants.

Use the optical and ray tables after the main calculations.
The original images also provide the blank translations for the noise test.
"""

from itertools import product

import numpy as np
import polars as pl
from budget import cross_sections
from followup import CHOICE, PATH, W, cases, optical_data
from population import rescale_loss
from size_ranges import evaluate

from optics import SOOT, index


def matched_oxygen(tables, raw=None):
    """Balance the marked and remaining rays by measured carbon jump."""
    t = tables["rays"]
    carbon = t["jump"].to_numpy()
    mark = t["tag"].to_numpy().astype(bool)
    oxygen = t.select("o0", "o1", "o2", "o3", "o4").to_numpy().T
    xs = tables["cross_sections"].filter(element="c")
    slope = xs["oxygen_m2"][0] / xs["carbon_m2"][0]
    blank = None if raw is None else np.load(raw / "blank_rays.npy")
    for width, offset in [(0, 0), *product([0.05, 0.025, 0.10], [0, 0.5])]:
        w = np.stack((mark, ~mark)).astype(float)
        if width:
            bins = np.floor(carbon / width + offset).astype(int)
            n = np.array([np.bincount(bins, weights=i) for i in w])
            # Give each group the same total weight in each bin.
            w *= n.min(0)[bins] / np.maximum(n[:, bins], 1)
            np.testing.assert_allclose(w[0].sum(), w[1].sum())
        c = w @ carbon
        tag, other = w @ oxygen.T / c[:, None]
        ratio = tag / other
        share = (other - tag) / (other - slope)
        row = dict(
            width=width,
            offset=offset,
            marked=int(np.count_nonzero(w[0])),
            rest=int(np.count_nonzero(w[1])),
            tag_c=c[0] / w[0].sum(),
            rest_c=c[1] / w[1].sum(),
            contrast=ratio[0],
            low=ratio.min(),
            high=ratio.max(),
            share=share[0],
            min_share=share.min(),
            max_share=share.max(),
        )
        if blank is not None:
            a, b = w @ (oxygen[0] + blank).T / c[:, None]
            row["count"] = len(a)
            for key, v in [("d", a / b), ("x", (b - a) / (b - slope))]:
                row[key + "05"], row[key + "95"] = np.quantile(v, [0.05, 0.95])
        yield row


def albedo(data, tables):
    """Condition on already overlapping absorption and scattering intervals."""
    q = tables["budget"].filter(obj=7, x=0.2, scale=1, rho=1.8, hc=1)
    d, f = q.select("d_nm", "f").row(0)
    for varied, trace in [(False, False), (False, True), (True, False)]:
        grid = cases(data, d, f, varied, trace)
        steps = range(750, 1001, 25)
        for fire, host in product(steps, repeat=2):
            a = grid[fire][0][:, None]
            b = grid[host][1][None, :]
            # Spectrum, layout, response, diameter, wavelength.
            valid = (abs(a - b) <= 0.1 * (a + b)).all(axis=(2, 3))
            i, j = np.where(valid[:, :, :8].all(axis=2))
            if not len(i):
                continue
            x, y = a[i, 0], b[0, j]
            ax = x[:, 1] / x.sum(axis=1)
            ay = y[:, 1] / y.sum(axis=1)
            err = abs(ax - ay)
            for n, (u, v) in enumerate(zip(i, j, strict=True)):
                yield dict(
                    varied=varied,
                    trace=trace,
                    fire=fire / 1000,
                    host=host / 1000,
                    organic_row=u,
                    soot_row=v,
                    small_fire=ax[n, 1, 0],
                    small_soot=ay[n, 1, 0],
                    gap_small=err[n, 1, 0],
                    fire_ssa=ax[n, 0, 0],
                    soot_ssa=ay[n, 0, 0],
                    gap450=err[n, 0, 0],
                    peak8=err[n, :, :8].max(),
                    pass9=bool(valid[u, v].all()) if not trace else None,
                    peak9=err[n].max() if not trace else None,
                    **{
                        f"gap{int(w)}_both": err[n, :, k].max()
                        for k, w in enumerate(W[:8])
                    },
                )


def size_check(data, tables):
    """Allow the two modeled populations to differ in their small diameter."""
    row = tables["budget"].filter(obj=7, x=0.2, scale=1, rho=1.8, hc=1)
    f = row["f"].item()
    names, k, _ = optical_data(data)
    dark = rescale_loss(1.31 + 1j * k[names.index(CHOICE), :8], PATH)
    size = np.arange(950, 1051)
    d = 0.15 * size[:, None]
    w = W[:8]
    x = cross_sections(d, w, 0, "dispersed", dark, SOOT)
    for mode in ("dispersed", "core", "skin"):
        y = cross_sections(d, w, f, mode, index(w), SOOT)
        a = x[1] / x.sum(axis=0)
        b = y[1] / y.sum(axis=0)
        gap = np.abs(a[:, None] - b[None, :])
        overlap = np.all(
            abs(x[:, :, None] - y[:, None])
            <= 0.10 * (x[:, :, None] + y[:, None]),
            axis=(0, 3),
        )
        for extent in range(6):
            keep = abs(size - 1000) <= 10 * extent
            free = keep[:, None] & keep[None, :]
            joint = free & overlap
            for kind, valid in [
                ("albedo_only", free),
                ("all_cross_sections", joint),
                ("same_size", joint & np.eye(len(size), dtype=bool)),
            ]:
                i, j = np.unravel_index(
                    np.argmin(np.where(valid, gap[:, :, 0], np.inf)),
                    valid.shape,
                )
                if not valid[i, j]:
                    raise ValueError("Lost the central diameter")
                yield dict(
                    mode=mode,
                    extent=extent,
                    criterion=kind,
                    count=valid.sum(),
                    gap=gap[i, j, 0],
                    fire_d=d[i, 0],
                    host_d=d[j, 0],
                    fire=a[i, 0],
                    host=b[j, 0],
                    worst_band=gap[valid].max(1).min(),
                )


def run(data):
    """Recompute the independent oxygen and albedo controls from tables."""
    tables = {
        key: pl.read_csv(data / f"{key}.csv", infer_schema_length=None)
        for key in ("rays", "cross_sections", "budget", "hold_scan")
    }
    raw = data if (data / "blank_rays.npy").exists() else None
    checks = pl.DataFrame(list(matched_oxygen(tables, raw)))
    checks.write_csv(data / "thickness.csv")
    pl.DataFrame(list(size_check(data, tables))).write_csv(
        data / "diameters.csv"
    )
    t = pl.DataFrame(list(albedo(data, tables)), infer_schema_length=None)
    summary = []
    for varied, trace in [(False, False), (False, True), (True, False)]:
        subset = t.filter(varied=varied, trace=trace)
        prior = tables["hold_scan"].filter(
            pl.col("fire").is_between(0.75, 1),
            pl.col("host").is_between(0.75, 1),
            varied=varied,
            trace=trace,
        )
        if subset.height != prior["pass_all8"].sum():
            raise ValueError("Failed to recover earlier matches")
        for key in ("gap_small", "gap450", "gap450_both", "peak8"):
            values = subset[key]
            summary.append(
                dict(
                    varied=varied,
                    trace=trace,
                    measurement=key,
                    count=len(values),
                    minimum=values.min(),
                    maximum=values.max(),
                    narrow=(values <= 0.04).sum(),
                    wide=(values <= 0.06).sum(),
                )
            )
    pl.DataFrame(summary).write_csv(data / "albedo_summary.csv")
    t.write_csv(data / "albedo.csv")
    result = pl.DataFrame(
        list(evaluate(data, tables)), infer_schema_length=None
    )
    result.write_csv(data / "size_ranges.csv")
