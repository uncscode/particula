"""Independent 3-D sensitivity test with the sequential ADDA 1.4.0 solver.

Use the archived 093 region 7 columns, at a prescribed total thickness per
ray. Reordering materials along a ray preserves every projected amount.
This is a conditional reconstruction of a free particle without a substrate.
"""

import argparse
import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from optics import CHAR, RICH, SOOT, diameter, index, mix, sphere

PITCH = 35.0


def distribute(values):
    """Nearest integer total, largest remainders within. Stable tie breaks."""
    base = np.floor(values).astype(int)
    missing = int(np.rint(values.sum())) - base.sum()
    base[np.argsort(base - values, kind="stable")[:missing]] += 1
    return base


def assignment(table, marked, allocation):
    """Use the edge-jump budget to set a pure-carbon thickness in nm."""
    # Pure C at 1.8 g/cm³. Cross section from cross_sections.csv.
    cross = 75.3103906e-24
    assigned = 0.2 * table["jump"].to_numpy() * (marked > 0)
    if allocation != "matched":
        from footprint import pattern

        cap, cy, cx = (
            (0.75, 19, 6) if allocation == "compact" else (0.35, 15, 7)
        )
        pos, patterns = pattern(
            table.with_columns((pl.col("a_soot") > 0).alias("tag")), cap
        )
        patch = patterns[np.all(pos == [cy, cx], axis=1)].squeeze()
        np.testing.assert_allclose(patch.sum(), assigned.sum())
        assigned = patch
    soot = assigned * 12.011 * 1.6605390666e-27 * 1e6 / (1.8 * cross)
    return soot


def thickness(table, allocation, carbon):
    """Assign both materials to rays prior to discretization."""
    total = table["a_org"].to_numpy() + table["a_soot"].to_numpy()
    alt = (
        table["b_org"].to_numpy()
        + table["b_salt"].to_numpy()
        + table["b_soot"].to_numpy()
    )
    host = table["a_org"].to_numpy()
    marked = table["a_soot"].to_numpy()
    second = table["b_soot"].to_numpy()
    # Area of one Snew pixel from Xvalue * Yvalue / N in 093.
    raw_b = second * 1226.4957264958405 / PITCH**2
    if carbon:
        jump = table["jump"].to_numpy()
        if jump.min() <= 0:
            raise ValueError("Positive C jump required")
        total = jump * total.sum() / jump.sum()
    if allocation == "a":
        soot = marked
    elif allocation == "b":
        soot = second * total.sum() / alt.sum()
    elif allocation == "swap":
        # Direct substitution at fixed thickness would overfill 24 rays.
        # Keep the host and swapped profile, scaling both to the same volume.
        scale = total.sum() / (host + raw_b).sum()
        soot = raw_b * scale
        total = (raw_b + host) * scale
    elif allocation == "amount":
        # Same fraction as the swap but keep the original outer profile.
        soot = (
            marked
            * raw_b.sum()
            / (host + raw_b).sum()
            * total.sum()
            / marked.sum()
        )
    elif allocation == "budget":
        # Rounded 4% whole-object soot volume, distributed by tagged C jump.
        weight = table["jump"].to_numpy() * (marked > 0)
        soot = weight * 0.04 * total.sum() / weight.sum()
    elif allocation in ("matched", "compact", "spread"):
        soot = assignment(table, marked, allocation)
    elif allocation == "none":
        soot = np.zeros_like(total)
    else:
        raise ValueError(allocation)
    return total, soot, marked, host


def shape(table, allocation, layout, refine, carbon=False):
    """Build explicit columns and verify the integer projection exactly.

    Keep the Particles silhouette, area, total thickness and external size
    at each ray. With the Snew fraction, scale its soot profile by one
    constant to fit that fixed volume. The rest is the organic host.
    """
    y, x = table["y"].to_numpy(), table["x"].to_numpy()
    total, soot, marked, host = thickness(table, allocation, carbon)
    if np.any((soot < 0) | (soot > total)):
        raise ValueError("Infeasible allocation at fixed silhouette")
    step = PITCH / refine
    size = refine**2
    if carbon:
        full = distribute(total * size / step)
    elif allocation == "swap":
        full = distribute(soot * size / step) + distribute(
            (total - soot) * size / step
        )
    else:
        full = distribute(marked * size / step) + distribute(host * size / step)
    dark = distribute(soot * size / step)
    if np.any(dark > full):
        raise ValueError("Infeasible discretization")
    return voxelize(x, y, full, dark, refine, layout), step


def voxelize(x, y, full, dark, refine, layout):
    """Distribute integer heights over subcolumns, checking each projection."""
    size = refine**2
    rows = []
    for i, (u, v, n, num_dark) in enumerate(zip(x, y, full, dark, strict=True)):
        # Share each native ray as evenly as possible among its subcolumns.
        for j in range(size):
            count = (n + size - 1 - j) // size
            k = (num_dark + size - 1 - j) // size
            if count == 0:
                continue
            dx, dy = j % refine, j // refine
            start = 0 if layout == "flat" else -(count // 2)
            z = np.arange(count)
            if layout in ("flat", "middle"):
                material = (z >= (count - k) // 2) & (z < (count - k) // 2 + k)
            elif layout == "top":
                material = z >= count - k
            elif layout == "balanced":
                lower = (k + (dx + dy + u + v) % 2) // 2
                material = (z < lower) | (z >= count - (k - lower))
            elif layout == "split":
                material = (z < k // 2) | (z >= count - k + k // 2)
            else:
                raise ValueError(layout)
            rows.extend(
                (refine * u + dx, refine * v + dy, start + j0, 1 + int(v0), i)
                for j0, v0 in enumerate(material)
            )
    geom = np.asarray(rows, dtype=int)
    np.testing.assert_array_equal(
        np.bincount(geom[:, 4], minlength=len(x)), full
    )
    np.testing.assert_array_equal(
        np.bincount(geom[geom[:, 3] == 2, 4], minlength=len(x)), dark
    )
    geom[:, 2] -= geom[:, 2].min()
    return geom[:, :4]


def solve(exe, geom, step, wave, materials, direction, pol="rrc", eps=6):
    """Solve for both transverse polarizations. Use µm in ADDA."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        indices = np.array(materials)[: geom[:, 3].max()]
        np.savetxt(
            path / "shape.dat",
            geom,
            fmt="%d",
            comments="",
            header=f"Nmat={len(indices)}",
        )
        # Normalizing here also makes propagation along a diagonal explicit.
        unit = np.array(direction) / np.linalg.norm(direction)
        args = [
            exe,
            "-shape",
            "read",
            "shape.dat",
            "-dpl",
            wave / step,
            "-lambda",
            wave * 1e-3,
            "-m",
            *np.column_stack((indices.real, indices.imag)).ravel(),
            "-prop",
            *unit,
            "-scat_matr",
            "none",
            "-sym",
            "no",
            "-pol",
            pol,
            "-eps",
            eps,
            "-no_vol_cor",
            "-dir",
            "result",
        ]
        if pol == "rrc":
            args += ["-store_int_field"]
        result = subprocess.run(  # noqa: S603 (user-selected local ADDA)
            list(map(str, args)),
            cwd=work,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(result.stdout[-800:] + result.stderr[-800:])
        d = path / "result"
        table = np.zeros(tuple(np.max(geom[:, :3], axis=0) + 1), dtype=int)
        table[tuple(geom[:, :3].T)] = geom[:, 3]
        if (table > 0).sum() != len(geom):
            raise ValueError("Duplicate voxel")
        rows = []
        for suffix in ["X", "Y"]:
            vals = {
                k: float(v)
                for k, _, v in (
                    line.split()
                    for line in (d / f"CrossSec-{suffix}")
                    .read_text()
                    .splitlines()
                )
            }
            absorption = vals["Cabs"]
            if not 0 < absorption <= vals["Cext"]:
                raise ValueError("Nonphysical ADDA result")
            soot = 0.0
            if pol == "rrc":
                field = np.loadtxt(
                    d / f"IntField-{suffix}", skiprows=1, usecols=(0, 1, 2, 3)
                )
                pixels = field[:, :3] * 1000 / step
                pixels -= pixels.min(0)
                np.testing.assert_allclose(pixels, np.rint(pixels), atol=1.0e-6)
                label = table[tuple(np.rint(pixels).astype(int).T)]
                np.testing.assert_array_equal(
                    np.bincount(label), np.bincount(geom[:, 3])
                )
                # Incident unit field. For radiative-reaction polarizability,
                # the volume loss integral must reproduce ADDA absorption.
                loss = (
                    2
                    * np.pi
                    / (wave * 0.001)
                    * (step * 0.001) ** 3
                    * (indices[label - 1] ** 2).imag
                    * field[:, 3]
                )
                np.testing.assert_allclose(loss.sum(), absorption, rtol=2e-6)
                soot = loss[label == 2].sum()
            rows.append([absorption, vals["Cext"], soot])
        return np.mean(rows, axis=0)


def directions():
    """Axis and corner directions of a degree-five Lebedev quadrature."""
    for j in range(3):
        for sign in (1, -1):
            yield tuple(sign * np.eye(3, dtype=int)[j]), 1 / 15
    for triple in itertools.product([1, -1], repeat=3):
        yield triple, 3 / 40
    for triple in itertools.product([1, 0, -1], repeat=3):
        if triple.count(0) == 1:
            yield triple, 4 / 105


def benchmark(exe, wave, n, m):
    """Compare a discretized sphere with a Particula sphere of equal volume."""
    grid = np.indices((n, n, n)).reshape(3, -1).T
    inside = grid[np.linalg.norm(grid - (n - 1) / 2, axis=1) <= n / 2]
    geom = np.column_stack([inside, np.ones(len(inside), dtype=int)])
    step = 390.533 / diameter(len(inside))
    ref = sphere(390.533, wave, m)
    return (
        solve(exe, geom, step, wave, [m], (0, 0, 1))[:2]
        / (np.array(ref) * 1e12)
        - 1
    )


def cases(stage):  # noqa: C901 (explicit experimental design)
    """Prescribed tests, each with both incident polarizations."""
    if stage == "path_test":
        for refinement in (2, 3, 4):
            for wave in (450, 550, 660, 870):
                yield wave, "none", "middle", refinement, "rrc", "C5_19_b", 14
    elif stage == "boundary":
        # The 870 nm absorption comparison approached the 10% boundary.
        for refinement in [5, 6]:
            for a, label in [("matched", "reference"), ("none", "C3_16")]:
                yield 870, a, "middle", refinement, "rrc", label, 14
    elif stage == "complete":
        for wave in (550, 660):
            yield wave, "none", "middle", 3, "rrc", "reference", 14
            for a, label in [
                ("matched", "reference"),
                ("none", "C3_16"),
                ("none", "reference"),
            ]:
                yield wave, a, "middle", 4, "rrc", label, 14
    elif stage == "refinement":
        # Stress the thinnest layer. Refine the high-contrast decision
        # first, then check both wavelengths at fixed angular quadrature.
        for wave in (870, 450):
            for a, layout, host in [
                ("matched", "middle", "reference"),
                ("none", "middle", "C3_16"),
                ("none", "middle", "reference"),
                ("matched", "top", "reference"),
                ("compact", "middle", "reference"),
                ("matched", "balanced", "reference"),
            ]:
                yield wave, a, layout, 4, "rrc", host, 14
    elif stage in ("spatial", "spatial_fine"):
        for wave in (450, 870):
            for obj in ("compact", "spread"):
                yield (
                    wave,
                    obj,
                    "middle",
                    2 if stage == "spatial" else 3,
                    "rrc",
                    "reference",
                    14,
                )
            if stage == "spatial":
                yield wave, "compact", "top", 2, "rrc", "reference", 14
    elif stage in ("wildfire_fine", "wildfire_angles"):
        for wave in (450, 550, 660, 870):
            r = 3 if stage == "wildfire_fine" else 2
            n = 14 if r == 3 else 26
            for label in ("C3_16", "C5_21"):
                yield wave, "none", "middle", r, "rrc", label, n
            if wave in (550, 660):
                yield wave, "matched", "middle", r, "rrc", "reference", n
    elif stage == "wildfire":
        for wave in (450, 550, 660, 870):
            for label in ("C3_16", "C5_21"):
                yield wave, "none", "middle", 2, "rrc", label, 14
            if wave in (550, 660):
                yield wave, "matched", "middle", 2, "rrc", "reference", 14
                yield wave, "none", "middle", 2, "rrc", "reference", 14
                yield wave, "none", "middle", 2, "rrc", "equivalent", 14
    elif stage in ("carbon", "resolution", "orient"):
        for wave in (870, 450):
            for label in ("reference", "equivalent", "fitted"):
                n = 26 if stage == "orient" else 14
                r = 3 if stage == "resolution" else 2
                yield wave, "none", "middle", r, "rrc", label, n
                if label == "reference":
                    for layout in ("middle", "top", "split"):
                        yield wave, "matched", layout, r, "rrc", label, n
    elif stage == "grid":
        for wave in (870, 450):
            for a, layout in [
                ("a", "middle"),
                ("b", "middle"),
                ("b", "top"),
                ("b", "split"),
                ("a", "flat"),
                ("b", "flat"),
                ("none", "middle"),
            ]:
                yield wave, a, layout, 2, "rrc", "reference", 14
    elif stage == "refine":
        for wave in (870, 450):
            for a, layout in [
                ("a", "middle"),
                ("b", "middle"),
                ("b", "top"),
                ("b", "split"),
            ]:
                yield wave, a, layout, 3, "rrc", "reference", 6
    elif stage == "controls":
        for wave in (870, 450):
            for a in ("a", "b"):
                yield wave, a, "middle", 2, "ldr", "reference", 6
                yield wave, a, "middle", 2, "rrc", "char", 14
    elif stage == "cross":
        for wave in (870, 450):
            for a in ("amount", "swap", "budget"):
                yield wave, a, "middle", 2, "rrc", "reference", 14
            yield wave, "budget", "middle", 2, "rrc", "char", 14
            yield wave, "none", "middle", 2, "rrc", "char", 14
    elif stage == "angles":
        for wave in (870, 450):
            for a in ("a", "b", "budget", "none"):
                yield wave, a, "middle", 2, "rrc", "reference", 26
    elif stage == "fine":
        for wave in (870, 450):
            for a in ("a", "b", "budget", "none"):
                yield wave, a, "middle", 3, "rrc", "reference", 14
    else:
        raise ValueError(stage)


def materials(table, out, host, w):
    """Select the incident-wavelength indices for each occupied material."""
    optics = [index(w, CHAR if host == "char" else RICH), SOOT]
    if host in ("C3_16", "C5_21", "C5_19_b"):
        fire = pl.read_csv(out.parent / "wildfire.csv")
        k = fire.filter((pl.col("sample") == host) & (pl.col("wave") == w))[
            "k"
        ].item()
        optics = [1.31 + 1j * k]
        if host == "C5_19_b":
            from population import rescale_loss

            optics = list(rescale_loss(optics, 0.775))
    if host in ("equivalent", "fitted"):
        from budget import mimics

        d = diameter((table["a_org"] + table["a_soot"]).sum() * PITCH**2)
        frac = 0.04043883891994321  # verified against the atomic budget
        if host == "equivalent":
            optics = [mix(frac, index(w), SOOT)]
        else:
            m = next(
                row
                for row in mimics(d, frac)
                if row["mode"] == "core"
                and row["d_nm"] == d
                and row["n"] == 1.49
                and row["wave"] == w
            )
            optics = [m["n"] + 1j * m["k"]]
    return optics


def run(exe, table, stage, out):
    """Run sequentially. Retain directional comparisons without field arrays."""
    import csv

    if stage == "sphere":
        rows = []
        for w in (870, 450):
            for n in (16, 24, 36):
                for optical, m in [("host", index(w)), ("soot", SOOT)]:
                    err = benchmark(exe, w, n, m)
                    rows.append(
                        dict(
                            wave=w,
                            n=n,
                            material=optical,
                            abs_err=err[0],
                            ext_err=err[1],
                        )
                    )
                    print(rows[-1], flush=True)
        pl.DataFrame(rows).write_csv(out)
        return
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "wave allocation layout refine pol host i ux uy uz weight voxels "
            "fraction abs_um2 ext_um2 soot_um2".split()
        )
        for w, a, layout, r, pol, host, n in cases(stage):
            carbon = stage in (
                "carbon",
                "resolution",
                "orient",
                "refinement",
                "boundary",
                "complete",
                "path_test",
            ) or stage.startswith(("wildfire", "spatial"))
            geom, step = shape(table, a, layout, r, carbon)
            optics = materials(table, out, host, w)
            values = []
            for i, (direction, weight) in enumerate(list(directions())[:n]):
                # Do not solve earlier directions twice.
                if (
                    stage in ("angles", "orient", "wildfire_angles") and i < 14
                ) or (stage == "fine" and a in ("a", "b") and i < 6):
                    continue
                if n == 26:
                    weight = (
                        1 / 21 if i < 6 else (9 / 280 if i < 14 else 4 / 105)
                    )
                if n == 6:
                    weight = 1 / 6
                row = solve(exe, geom, step, w, optics, direction, pol)
                writer.writerow(
                    [
                        w,
                        a,
                        layout,
                        r,
                        pol,
                        host,
                        i,
                        *direction,
                        weight,
                        len(geom),
                        np.mean(geom[:, 3] == 2),
                        row[0],
                        row[1],
                        row[2] if pol == "rrc" else None,
                    ]
                )
                values.append(weight * row)
                f.flush()
            x, y, z = np.sum(values, axis=0)
            print(
                w,
                a,
                layout,
                r,
                pol,
                host,
                n,
                "weighted contribution",
                round(x, 6),
                "share",
                round(z / x, 4) if pol == "rrc" else None,
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument(
        "stage",
        choices=[
            "sphere",
            "grid",
            "refine",
            "controls",
            "angles",
            "fine",
            "cross",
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
        ],
    )
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.exe.resolve(), pl.read_csv(args.table), args.stage, args.out)
