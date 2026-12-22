"""Reassemble directional cubatures and verify every stored geometry."""

import numpy as np
import polars as pl
from depth import PITCH, cases, directions, shape

STAGES = (
    "grid",
    "refine",
    "controls",
    "cross",
    "angles",
    "fine",
    "carbon",
    "resolution",
    "orient",
    "wildfire",
    "wildfire_fine",
    "wildfire_angles",
    "spatial",
    "spatial_fine",
    "refinement",
    "boundary",
    "complete",
    "path_test",
)


def paths(stage):
    """Use distinct names for the measured k and model tables."""
    return (
        stage + "_dda.csv"
        if stage in ("spatial", "wildfire")
        else stage + ".csv"
    )


def collect(data, stages):
    """Recombine extensions of the direction set before taking ratios."""
    sets = {}
    for stage in stages:
        origin = "carbon" if stage in STAGES[6:] else "archive"
        df = pl.read_csv(data / paths(stage))
        valid = set(row[:-1] for row in cases(stage))
        for k, g in df.group_by(
            "wave",
            "allocation",
            "layout",
            "refine",
            "pol",
            "host",
            maintain_order=True,
        ):
            if k not in valid:
                raise ValueError("Unexpected geometry")
            valid.remove(k)
            sets.setdefault((origin, *k), []).append(g)
        if valid:
            raise ValueError("Missing case")
    return sets


def centres(geom, step):
    """Report centre separation relative to maximum 3-D and projected radius."""
    nodes = geom[:, :3] * step
    marked = geom[:, 3] == 2
    xy = np.unique(geom[:, :2], axis=0) * step
    r = np.max(np.linalg.norm(nodes - nodes.mean(0), axis=1))
    rad = np.max(np.linalg.norm(xy - xy.mean(0), axis=1))
    if not marked.any():
        return None, None, None
    disp = nodes[marked].mean(0) - nodes.mean(0)
    return (
        np.linalg.norm(nodes[marked, :2].mean(0) - xy.mean(0)) / rad,
        np.linalg.norm(disp) / r,
        disp[2],
    )


def means(data, stages):
    """Use weights for 6, 14, or 26 directions on exactly the same voxels."""
    t = pl.read_csv(data / "depth.csv")
    prior = {}
    for key, parts in collect(data, stages).items():
        origin, w, a, layout, r, pol, host = key
        g = pl.concat(parts, how="vertical_relaxed").sort("i")
        np.testing.assert_array_equal(g["i"], np.arange(len(g)))
        if len(g) not in (6, 14, 26):
            raise ValueError("Partial angle set")
        np.testing.assert_array_equal(
            g.select("ux", "uy", "uz").to_numpy(),
            [d for d, _ in directions()][: len(g)],
        )
        geom, step = shape(t, a, layout, r, origin == "carbon")
        np.testing.assert_array_equal(g["voxels"], len(geom))
        frac = (geom[:, 3] == 2).mean()
        np.testing.assert_allclose(g["fraction"], frac)
        # Compare the entire voxel footprint for rotations of depth order.
        if origin == "carbon":
            vox = np.unique(geom[:, :2], axis=0, return_counts=True)
            for old, new in zip(prior.setdefault(r, vox), vox, strict=True):
                np.testing.assert_array_equal(old, new)
        xy, radial, dz = centres(geom, step)
        vals = g.select("abs_um2", "ext_um2", "soot_um2").to_numpy()
        for n, wt in [
            (6, [1 / 6] * 6),
            (14, [1 / 15] * 6 + [3 / 40] * 8),
            (26, [1 / 21] * 6 + [9 / 280] * 8 + [4 / 105] * 12),
        ]:
            if n > len(g):
                continue
            np.testing.assert_allclose(sum(wt), 1.0)
            abs_um2, ext, carbon = np.array(wt) @ vals[:n]
            if not 0 < abs_um2 <= ext:
                raise ArithmeticError("Nonphysical mean")
            if pol == "rrc" and not 0 <= carbon <= abs_um2:
                raise ArithmeticError("Loss partition")
            yield dict(
                shape=origin,
                wave=w,
                allocation=a,
                layout=layout,
                refine=r,
                pol=pol,
                host=host,
                directions=n,
                voxels=len(geom),
                fraction=frac,
                volume_nm3=len(geom) * (PITCH / r) ** 3,
                offset_xy=xy,
                offset_3d=radial,
                dz_nm=dz,
                abs_um2=abs_um2,
                sca_um2=ext - abs_um2,
                share=carbon / abs_um2 if pol == "rrc" else None,
                lo=vals[:n, 0].min(),
                hi=vals[:n, 0].max(),
            )


def run(data, out, stages=STAGES):
    """Summarize the ADDA calculations on supplied directional tables."""
    sections(data, out)
    df = pl.DataFrame(list(means(data, stages)), infer_schema_length=None)
    df.sort(
        "shape",
        "wave",
        "allocation",
        "layout",
        "host",
        "refine",
        "directions",
        "pol",
    ).write_csv(out / "dda.csv")


def sections(data, out):
    """Store a common vertical section through the most marked x column."""
    t = pl.read_csv(data / "depth.csv")
    column = (
        t.filter(pl.col("a_soot") > 0)
        .group_by("x")
        .agg(pl.col("jump").sum())
        .sort("jump", descending=True)["x"][0]
    )
    rows = []
    for layout in ("middle", "top", "balanced"):
        geom, pitch = shape(t, "matched", layout, 4, True)
        selection = geom[geom[:, 0] == 4 * column + 1]
        # x is native horizontal coordinate. y and z are subcell indices.
        for y in np.unique(selection[:, 1]):
            line = selection[selection[:, 1] == y]
            marked = line[line[:, 3] == 2, 2]
            first = int(line[:, 2].min())
            last = int(line[:, 2].max())
            if last - first + 1 != len(line):
                raise ValueError("Non-contiguous slice")
            rows.append(
                dict(
                    layout=layout,
                    pitch_nm=pitch,
                    x=int(column),
                    y=int(y),
                    first=first,
                    last=last,
                    soot=" ".join(str(i) for i in sorted(marked)),
                )
            )
    pl.DataFrame(rows).write_csv(out / "section.csv")
