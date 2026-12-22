"""Reduce stored directional ADDA calculations and check projected budgets."""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from paper_scores import index
from relief import PITCH, design, layers
from visibility import references

from optics import absorption, diameter


def schedules(folder):
    """Group directions with the same materials, layout and grid."""
    for name in ["initial", "high", "controls"]:
        t = pl.read_csv(folder / f"relief_{name}.csv")
        if "control" not in t.columns:
            t = t.with_columns(pl.lit("standard").alias("control"))
        yield from t.partition_by(
            "wave", "layout", "refine", "load", "rule", "control"
        )


def summary(folder):
    """Keep direction and numerical checks separate from orientation means."""
    sites = pl.read_csv(folder / "flaming.csv")
    for tab in schedules(folder):
        r = tab.row(0, named=True)
        geom = layers(sites, r["refine"], r["layout"], r["load"])
        if (
            len(geom) != r["voxels"]
            or np.sum(geom[:, 3] == 2) != r["soot_voxels"]
        ):
            raise ValueError("Inconsistent inventory")
        v = len(geom) * (PITCH / r["refine"]) ** 3
        f = r["soot_voxels"] / r["voxels"]
        for order in [6, 14, 26]:
            rule = list(design(order))
            if tab.height < len(rule):
                continue
            ids, vecs, weights = zip(*rule, strict=True)
            t = tab.sort("id").head(len(rule))
            np.testing.assert_array_equal(ids, t["id"].to_numpy())
            np.testing.assert_array_equal(
                vecs, t.select("dx", "dy", "dz").to_numpy()
            )
            np.testing.assert_allclose(sum(weights), 1)
            x = t.select("abs_um2", "ext_um2", "soot_um2").to_numpy()
            a, e, s = np.array(weights) @ x
            b = x[:, 0]
            d = diameter(v)
            yield dict(
                **{
                    k: r[k]
                    for k in [
                        "wave",
                        "layout",
                        "refine",
                        "load",
                        "rule",
                        "control",
                    ]
                },
                order=order,
                d_nm=d,
                volume_um3=v * 1e-9,
                volume_share=f,
                mean=a,
                sca=e - a,
                power=s / a if np.isfinite(s) else None,
                normal=b[4],
                minimum=b.min(),
                maximum=b.max(),
                sphere_core=absorption(d, r["wave"], f, "core").item() * 1e12
                if r["control"] == "standard"
                else None,
                sphere_mixed=absorption(d, r["wave"], f, "dispersed").item()
                * 1e12
                if r["control"] == "standard"
                else None,
            )


def projection_check(folder):
    """Construct nonnegative endmembers that close the measured average.

    The target fixes one linear combination. Solving for a component does
    not measure it. The comparison with the two reported reference classes
    tests whether even this forced match looks like a known spectrum.
    """
    t = pl.read_csv(folder / "flaming.csv")
    n = t.height
    ec, marked = t["eligible"].sum(), t["soot"].sum()
    p = pl.read_csv(folder / "anchors.csv").filter(panel=2, kind="blue")
    observed = p["od"].to_numpy()
    observed = observed / observed[-1]
    v = references(folder)
    v = {k: g / g[-1] for k, g in v.items()}
    for host, outer in [(25, 28), (31, 28), (25, 37), (25, 19)]:
        for load in [1, 2, 3]:
            for q in [1.0, 1.5, 2.0, 3.0]:
                dark = load * q * marked
                inside = 3 * ec - load * marked
                total = dark + inside + n - ec
                forced = (
                    total * observed - inside * v[host] - (n - ec) * v[outer]
                ) / dark
                inner = (load * q * forced + (3 - load) * v[host]) / (
                    load * q + 3 - load
                )
                recovered = (
                    (n - ec) * v[outer]
                    + 3 * (ec - marked) * v[host]
                    + marked * (load * q + 3 - load) * inner
                ) / total
                np.testing.assert_allclose(observed, recovered, atol=1.0e-12)
                for phase, spectrum in [
                    ("forced", forced),
                    ("marked", inner),
                    ("unmarked", v[host]),
                    ("rim", v[outer]),
                ]:
                    curve = spectrum / spectrum.max()
                    a, c, g, j = curve[[74, 105, 290, 420]]
                    rms = np.array(
                        [
                            np.mean((curve - v[k] / v[k].max()) ** 2) ** 0.5
                            for k in range(1, 13)
                        ]
                    )
                    yield dict(
                        host=host,
                        outer=outer,
                        load=load,
                        q=q,
                        phase=phase,
                        minimum=spectrum.min(),
                        aromatic=a / j / v[3][74],
                        si=index(a, c, g, j),
                        nearest=rms.argmin() + 1,
                        rms=rms.min(),
                        residual=np.abs(recovered - observed).max(),
                    )


def main(folder):
    """Write directional averages and the forced spectral allocation."""
    pl.DataFrame(list(summary(folder)), infer_schema_length=None).write_csv(
        folder / "relief_summary.csv"
    )
    pl.DataFrame(list(projection_check(folder))).write_csv(
        folder / "forced.csv"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
