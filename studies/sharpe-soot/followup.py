"""Additional optical bands for the selected pair and its competitors."""

from itertools import product

import numpy as np
import polars as pl
from budget import WAVES, cross_sections
from population import rescale_loss

from optics import LOW, SOOT, index, sphere

EXTRA = (405, 532, 781, 950, 1064)
W = np.r_[WAVES, EXTRA]
PATH = 0.775
PATH_GRID = range(675, 1126, 25)
CHOICE = "C5_19_b"


def optical_data(data):
    """Verify sample order before joining bands of the same particle."""
    tables = [
        pl.read_csv(data / file) for file in ("wildfire.csv", "extra_bands.csv")
    ]
    names = [a["sample"].unique(maintain_order=True).to_list() for a in tables]
    if names[0] != names[1] or len(names[0]) != 16:
        raise ValueError("Fire material labels differ")
    t = pl.concat(
        [a.with_columns(pl.col("wave").cast(pl.Float64)) for a in tables]
    )
    k = np.stack(
        [t.filter(pl.col("sample") == key)["k"].to_numpy() for key in names[0]]
    )
    for key in names[0]:
        np.testing.assert_array_equal(
            t.filter(pl.col("sample") == key)["wave"], W
        )
    trace = pl.read_csv(data / "eels.csv")
    logging = np.interp(W[:-1], trace["wave"], trace["n"]) + 1j * np.interp(
        W[:-1], trace["wave"], trace["k"]
    )
    return names[0], k, logging


def frozen(data, d, f):
    """Keep a single spectrum, the same path ratio and the same skin."""
    names, k, trace = optical_data(data)
    dark = rescale_loss(1.31 + 1j * k[names.index(CHOICE)], PATH)
    for model, host in [("fit", index(W)), ("trace", trace)]:
        w = W[: len(host)]
        for size in (d, 150.0):
            a, s = cross_sections(size, w, f, "skin", host, SOOT)
            x, y = cross_sections(
                size, w, 0.0, "dispersed", dark[: len(w)], SOOT
            )
            for i, q in enumerate(w):
                yield dict(
                    model=model,
                    diameter=size,
                    wave=q,
                    n=dark[i].real,
                    k=dark[i].imag,
                    host_n=host[i].real,
                    host_k=host[i].imag,
                    a=a[i],
                    s=s[i],
                    other_a=x[i],
                    other_s=y[i],
                    err_a=abs(x[i] - a[i]) / (x[i] + a[i]),
                    err_s=abs(y[i] - s[i]) / (y[i] + s[i]),
                    ssa=s[i] / (s[i] + a[i]),
                    other_ssa=y[i] / (x[i] + y[i]),
                )


def cases(
    data,
    d,
    f,
    varied,
    trace_grid=False,
    *,
    scale=(1.0,),
    paths=PATH_GRID,
):
    """Construct candidate measurements for all internal spherical layouts."""
    names, curves, trace = optical_data(data)
    w = W[:-1] if trace_grid else W
    dimensions = np.multiply.outer([d, 150], scale).reshape(-1, 1, 1)
    adjust = [-0.03, 0, 0.03] if varied else [0]
    fire = np.array(
        [1.31 + dn + 1j * k[: len(w)] for dn, k in product(adjust, curves)]
    )
    labels = list(
        product(
            adjust,
            [0.053, 0.056, 0.059] if varied else [0.056],
            [-0.01, 0.49, 0.99] if varied else [0.49],
        )
    )
    hosts = np.stack(
        [
            trace + dn if trace_grid else index(w, (1.49 + dn, k, g))
            for dn, k, g in labels
        ]
    )
    if trace_grid and varied:
        raise ValueError("Trace test uses the reported central curve")
    candidates = {}
    for step in paths:
        r = step / 1000
        alt = rescale_loss(fire, r)
        sides = rescale_loss(hosts, r)
        a, e = sphere(dimensions, w, alt)
        target = np.concatenate(
            [
                cross_sections(dimensions, w, f, m, sides, b)
                for m, b in product(
                    ["dispersed", "core", "skin"],
                    [SOOT, LOW] if varied else [SOOT],
                )
            ],
            axis=2,
        )
        candidates[step] = (
            1e12 * np.array([a, e - a]).transpose(2, 0, 1, 3),
            target.transpose(2, 0, 1, 3),
        )
    return candidates


def wider(data, d, f):
    """Retain the minimax discrepancy and count of fits for each pair."""
    for varied, trace in [(False, False), (False, True), (True, False)]:
        grid = cases(data, d, f, varied, trace)
        for fire, host in product(grid, repeat=2):
            a = grid[fire][0][:, None]
            b = grid[host][1][None, :]
            errors = (abs(a - b) / (a + b)).max(axis=(2, 3))
            original = errors[:, :, :4].max(axis=2)
            valid = original <= 0.1
            desc = dict(
                varied=varied,
                trace=trace,
                fire=fire / 1000,
                host=host / 1000,
                pairs=valid.size,
                passing=int(valid.sum()),
                best=original.min(),
            )
            for i, wave in enumerate(EXTRA):
                if i + 4 < errors.shape[2]:
                    desc[f"pass_{wave}"] = int(
                        np.sum(valid & (errors[:, :, i + 4] <= 0.10))
                    )
            for n in (8, 9):
                if n <= errors.shape[2]:
                    cur = errors[:, :, :n].max(axis=2)
                    desc[f"pass_all{n}"] = int(np.sum(cur <= 0.1))
                    desc[f"min_all{n}"] = cur.min()
            yield desc


def run(data, out, d, f):
    """Check every original case before scoring extra wavelengths."""
    pair = pl.DataFrame(list(frozen(data, d, f)))
    pair.write_csv(out / "hold_spectrum.csv")
    scores = pl.DataFrame(list(wider(data, d, f)), infer_schema_length=None)
    old = pl.read_csv(out / "single.csv").filter(pl.col("channels") == 16)
    current = scores.filter(
        (~pl.col("trace"))
        & pl.col("fire").is_between(0.75, 1.0)
        & pl.col("host").is_between(0.75, 1.0)
    )
    np.testing.assert_array_equal(current["passing"], old["passing"])
    np.testing.assert_allclose(current["best"], old["minimum"], rtol=1e-10)
    scores.write_csv(out / "hold_scan.csv")
