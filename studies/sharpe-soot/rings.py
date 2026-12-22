"""Optional angular scattering experiment for the two specified materials.

Integrate the first Mueller column over detector rings. Polarization is
perpendicular minus parallel intensity, divided by their sum. The ring
cross sections are in square micrometers. Run after unpacking source data.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from depth import directions, materials, shape
from particula.optics import get_mie_coefficients, get_scattering_amplitudes
from study import check_import

from optics import SOOT, _shell, diameter, index, mix, shell, sphere


def rings(n=4):
    """Gauss nodes in cosine for 85–95 and 130–140 degree apertures."""
    z, w = np.polynomial.legendre.leggauss(n)
    lo, hi = np.cos(np.deg2rad([[95, 140], [85, 130]]))[:, :, None]
    return np.arccos((lo + hi + (hi - lo) * z) / 2), (hi - lo) * w / 2


def solve(exe, geom, step, wave, indices, direction, nphi=16):
    """Use ADDA to calculate the unpolarized response for one incidence."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        np.savetxt(
            path / "shape.dat",
            geom,
            fmt="%d",
            comments="",
            header=f"Nmat={len(indices)}",
        )
        unit = np.asarray(direction) / np.linalg.norm(direction)
        theta, weights = rings()
        grid = "\n".join(str(v) for v in np.rad2deg(theta).ravel())
        (path / "scat_params.dat").write_text(
            f"global_type=grid\ntheta:\ntype=values\nN={theta.size}\n"
            f"values=\n{grid}\nphi:\ntype=range\nN={nphi}\n"
            f"min=0\nmax={360 - 360 / nphi}\n"
        )
        args = [
            exe,
            "-shape",
            "read",
            "shape.dat",
            "-dpl",
            wave / step,
            "-lambda",
            wave * 0.001,
            "-m",
            *np.array(indices, dtype=complex).view(float),
            "-prop",
            *unit,
            "-scat_matr",
            "muel",
            "-store_scat_grid",
            "-sym",
            "no",
            "-pol",
            "rrc",
            "-eps",
            6,
            "-no_vol_cor",
            "-dir",
            "result",
        ]
        subprocess.run(  # noqa: S603 (explicit user-supplied solver)
            list(map(str, args)),
            cwd=path,
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=180,
        )
        vals = np.loadtxt(path / "result/mueller_scatgrid", skiprows=1)
        angles = vals[:, 0].reshape(theta.shape + (nphi,))
        np.testing.assert_allclose(
            angles,
            np.broadcast_to(np.rad2deg(theta)[..., None], angles.shape),
            atol=0.006,
        )
        factors = 2 * np.pi * (wave * 0.001 / (2 * np.pi)) ** 2
        return np.array(
            [
                factors
                * (weights * vals[:, j].reshape(angles.shape).mean(-1)).sum(-1)
                for j in (2, 6)
            ]
        )


def response(d, w, case, dark, f):
    """Mie ring integrals with an independent full-angle closure check."""
    m = dark if case == "none" else mix(f, index(w), SOOT)
    if case in ["core", "skin"]:
        v, a, h = (
            (f, SOOT, index(w)) if case == "core" else (1 - f, index(w), SOOT)
        )
        coeff = _shell(
            np.pi * d / w,
            *[np.full(d.shape, z) for z in (np.cbrt(v), a, h)],
            6,
            coefficients=True,
        )
        ab, ex = shell(d, w, v, a, h)
    else:
        coeff = get_mie_coefficients(m, np.pi * d / w)
        ab, ex = sphere(d, w, m)

    def integrate(th, weights):
        s = get_scattering_amplitudes(coeff, th)
        r = abs(s.perpendicular) ** 2
        parallel = abs(s.parallel) ** 2
        return (
            np.stack(
                [
                    ((r + parallel) / 2 * weights).sum(-1),
                    ((r - parallel) / 2 * weights).sum(-1),
                ]
            )
            * w**2
            * 1e-6
            / (2 * np.pi)
        )

    z, zwt = np.polynomial.legendre.leggauss(48)
    tot = integrate(np.arccos(z), zwt)[0]
    np.testing.assert_allclose(tot, (ex - ab) * 1e12, rtol=1e-9)
    sums = np.array([integrate(a, u) for a, u in zip(*rings(), strict=True)])
    more = np.array([integrate(a, u) for a, u in zip(*rings(12), strict=True)])
    np.testing.assert_allclose(sums, more, rtol=1e-7, atol=1e-12)
    return np.stack([*sums[:, 0], *(sums[:, 1] / sums[:, 0])]).T


def sphere_test(exe, table, data):
    """Check the Mueller sign and normalization on an equal-volume sphere."""
    g = 30
    grid = np.indices((g, g, g)).reshape(3, -1).T
    inside = grid[np.linalg.norm(grid - (g - 1) / 2, axis=1) <= g / 2]
    geom = np.column_stack([inside, np.ones(len(inside), int)])
    ref = diameter((table["a_org"] + table["a_soot"]).sum() * 35**2)
    step = ref / diameter(len(inside))
    for wave in [450, 870]:
        dark = materials(table, data / "rings.csv", "C5_19_b", wave)
        dda = solve(exe, geom, step, wave, dark, [0, 0, 1])
        for d0 in [ref, 150.0]:
            d = d0 * np.linspace(0.95, 1.05, 101)
            for mode in ["none", "skin", "core", "dispersed"]:
                calc = response(d, wave, mode, dark[0], 0.04043883891994321)
                if mode == "none" and d0 == ref:
                    np.testing.assert_allclose(dda[0], calc[50, :2], rtol=0.04)
                    np.testing.assert_allclose(
                        -dda[1] / dda[0], calc[50, 2:], atol=0.015
                    )
                for size, (s90, s135, p90, p135) in zip(d, calc, strict=True):
                    yield dict(
                        wave=wave,
                        mode=mode,
                        size=size,
                        s90=s90,
                        s135=s135,
                        p90=p90,
                        p135=p135,
                    )


def trials():
    """First test polarization, then perturb the 450 nm intensity test."""
    for ref, n in [(2, 14), (3, 14), (2, 26), (4, 14)]:
        for wave in [450, 870]:
            for alloc in ["none", "matched"]:
                yield ref, n, wave, alloc, "middle", 1.0
    for scale in (1.0, 0.95, 1.05):
        for alloc, layout in [
            ("none", "middle"),
            ("matched", "middle"),
            ("matched", "balanced"),
        ]:
            if scale != 1 or layout != "middle":
                yield 3, 14, 450, alloc, layout, scale
    for alloc in ["none", "matched"]:
        yield 3, 14, 450, alloc, "flat", 1.0


def run(exe, table, data):
    """Combine directions before dividing polarized by total intensity."""
    for ref, n, wave, alloc, layout, scale in trials():
        host = "C5_19_b" if alloc == "none" else "reference"
        indices = materials(table, data / "rings.csv", host, wave)
        geom, step = shape(table, alloc, layout, ref, True)
        tot = 0
        for i, (direction, weight) in enumerate(list(directions())[:n]):
            if n == 26:
                weight = [1 / 21, 9 / 280, 4 / 105][int(i >= 6) + int(i >= 14)]
            tot = tot + weight * solve(
                exe, geom, step * scale, wave, indices, direction
            )
        p90, p135 = -tot[1] / tot[0]
        yield dict(
            refine=ref,
            directions=n,
            wave=wave,
            allocation=alloc,
            layout=layout,
            scale=scale,
            s90=tot[0, 0],
            s135=tot[0, 1],
            p90=p90,
            p135=p135,
        )


def main():
    """Require an explicit ADDA executable, data folder and destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adda", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check_import()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pl.read_csv(args.data / "depth.csv")
    exe = args.adda.resolve()
    pl.DataFrame(list(sphere_test(exe, table, args.data))).write_csv(
        args.out / "ring_spheres.csv"
    )
    rows = []
    for row in run(exe, table, args.data):
        print(row, flush=True)
        rows.append(row)
    pl.DataFrame(rows).write_csv(args.out / "rings.csv")


if __name__ == "__main__":
    main()
