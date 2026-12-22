"""Bound bare scattering by passivity, then compare particular aggregates."""

from pathlib import Path

import numpy as np
import polars as pl
from cluster import DIRECTIONS, centers
from rival import CORE, D
from visibility import BANDS, PRIMARY, front, references, score

from optics import sphere


def cap(d, w, m):
    """Upper bound S/A for any shape, d is solid-volume diameter in nm."""
    chi = m**2 - 1
    if np.min(chi.imag) <= 0:
        raise ValueError("Strictly positive loss required")
    return (2 * np.pi / w) ** 3 * d**3 * abs(chi) ** 2 / (36 * chi.imag)


def experiment(folder):
    """Hold optical material fixed and vary volume and differential error."""
    t = pl.read_csv(folder / "witnesses.csv").filter(wave=532)
    evidence = pl.read_csv(folder / "seed_albedo.csv").filter(center=0.54)
    for r in t.iter_rows(named=True):
        m = r["core_n"] + 1j * r["core_k"]
        diameter = np.linspace(5, 500, 101)
        a, e = sphere(diameter, 532, m)
        if np.any(e / a - 1 > cap(diameter, 532, m) + 1e-8):
            raise ArithmeticError("Violation on sphere grid")
        for s in evidence.iter_rows(named=True):
            lower = s["lower"]
            for g in [1.0, 1.3, 2.0]:
                for mean in ["arithmetic", "geometric"]:
                    factor = np.exp(
                        np.log(g) ** 2 * (1 if mean == "arithmetic" else 1.5)
                    )
                    for x in [0.54, 0.63]:
                        d = x * 532 / np.pi
                        limit = cap(d, 532, m) * factor
                        yield dict(
                            model=r["model"],
                            figure=s["figure"],
                            color=s["color"],
                            mass_gsd=g,
                            mean=mean,
                            x=x,
                            d_nm=d,
                            factor=factor,
                            bound=limit,
                            albedo=limit / (1 + limit),
                            obs=lower / (1 - lower),
                            excess=(lower / (1 - lower)) / limit,
                            ea_critical=(1 - lower) * (1 + 1.25 * limit),
                            d_critical=d
                            * (lower / (1 - lower) / 1.25 / limit) ** (1 / 3),
                        )


def clusters(folder):
    """Weight equivalent directions before forming ratios or albedos."""
    t = pl.read_csv(folder / "cluster.csv")
    g = pl.read_csv(folder / "witnesses.csv")
    for rows in t.partition_by("width", "style", "wave", "model", "coated"):
        r = rows.row(0, named=True)
        c = bool(r["coated"])
        w = r["wave"]
        v = g.filter(wave=w, model=r["model"]).row(0, named=True)
        m = v["core_n"] + 1j * v["core_k"]
        np.testing.assert_equal(
            rows.select("dx", "dy", "dz").rows(), DIRECTIONS
        )
        np.testing.assert_allclose(
            r["nodes"] * r["pitch_nm"] ** 3, np.pi * (D if c else CORE) ** 3 / 6
        )
        p = rows.select("a_um2", "e_um2", "core_um2").to_numpy()
        if not c and np.any(p[:, 1] / p[:, 0] - 1 > cap(CORE, w, m)):
            raise ArithmeticError("Exceeded the homogeneous bound")
        for order, wt in [
            (6, [1, 0, 0]),
            (14, [0.4, 0.6, 0]),
            (26, [2 / 7, 9 / 35, 16 / 35]),
        ]:
            np.testing.assert_allclose(sum(wt), 1.0)
            a, e, core = wt @ p
            prefix = "total" if c else "bare"
            yield dict(
                width=r["width"],
                style=r["style"],
                wave=w,
                model=r["model"],
                coated=c,
                order=order,
                volume=r["dark"] / r["nodes"],
                a_um2=a,
                s_um2=e - a,
                share=core / a,
                ssa=1 - a / e,
                relative=a / v[prefix + "_abs"],
                relative_sca=(e - a) / v[prefix + "_sca"],
                departure=core / a - (v["share"] if c else 1.0),
                ratio_limit=None if c else cap(CORE, w, m),
            )


def chords(style, vec, h):
    """Project nonoverlapping tangent spheres onto the transverse plane."""
    z = np.asarray(vec) / np.linalg.norm(vec)
    u = np.cross(z, [0, 0, 1])
    u = u / np.linalg.norm(u)
    v = np.cross(z, u)
    d = CORE / np.cbrt(25)
    coords = d * centers(style) @ np.stack([u, v]).T
    axis = np.arange(-100 + h / 2, 100, h)
    x, y = np.meshgrid(axis, axis)
    total = 2 * np.sqrt(np.maximum(0.0, 1e4 - x * x - y * y))
    dark = np.zeros_like(total)
    for a, b in coords:
        dark += 2 * np.sqrt(
            np.maximum(0.0, (d / 2) ** 2 - (x - a) ** 2 - (y - b) ** 2)
        )
    if (dark > total + 1e-8).any():
        raise ArithmeticError("Overlapping domains")
    for t, diam in [(total, D), (dark, CORE)]:
        np.testing.assert_allclose(
            t.sum() * h * h, np.pi * diam**3 / 6, rtol=0.003
        )
    return axis, dark, total - dark


def images(folder):
    """Integrate Gaussian-averaged transmission with a blank exterior."""
    r = references(folder)
    core, host = [r[i] for i in PRIMARY]
    ix = front(core, host)
    sigma = 35.0 / np.sqrt(8 * np.log(2.0))
    for style in ["open", "close"]:
        for code, vec in enumerate(DIRECTIONS):
            for h in [1.0, 0.5, 0.25]:
                axis, s, b = chords(style, vec, h)
                points = (np.arange(-5, 6)[:, None] * 35 - axis) / sigma
                g = h / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * points**2)
                bands = []
                for i in ix:
                    loss = np.expm1(
                        -0.5 / 200 * (s * 2 * core[i] + b * host[i])
                    )
                    bands.append(-np.log1p(g @ loss @ g.T))
                for key in ["peak", "four", "jump"]:
                    od = np.stack(bands, -1)
                    arom, si, j = score(od, r[3][BANDS[0]], key)
                    gate = (arom > 0.35) & (j >= 0.05)
                    yield dict(
                        style=style,
                        step=h,
                        view=code,
                        scale=key,
                        eligible=gate.sum(),
                        positive=(si[gate] > 0.1).sum(),
                        max_si=si[gate].max(),
                        center=si[5, 5],
                    )


def main(folder):
    """Write separate external, angular and microscopy checks."""
    for key, fn in [
        ("shape_bound", experiment),
        ("cluster_od", images),
        ("cluster_result", clusters),
    ]:
        pl.DataFrame(list(fn(folder)), infer_schema_length=None).write_csv(
            folder / (key + ".csv")
        )


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
