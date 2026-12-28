"""Recalculate paired cloud cycles. Outputs go to a new directory."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile
import numpy as np
import polars as pl
import sim as s

HERE = Path(__file__).resolve().parent
DATA = (
    HERE.parents[1]
    / "website/public/study-data"
    / HERE.name
    / "figure-data.zip"
)


def anchor(output):
    """Table 3 in order of speed sequence, nitric acid and SO2."""
    cases = []
    times = []
    labels = []
    for order, depth in [((0.1, 0.2, 1.0), 100.0), ((1.0, 0.2, 0.1), 150.0)]:
        knots, top, bottom = s.path(order, depth, s.base(0.9), t0=3600.0)
        for acid in (0.0, 1.0):
            for sulfur in (0.0, 2.0):
                cases.append(
                    s.case(
                        *s.bins(s.CONT, 60),
                        hno3=acid,
                        so2=sulfur,
                        h2o2=0.5 if sulfur else 0.0,
                        knots=knots,
                    )
                )
                times.append(sorted([1.0, 3600.0] + top + bottom))
                labels.append((order, acid, sulfur))
    for (order, acid, sulfur), r in zip(
        labels, s.run(cases, times), strict=True
    ):
        if order[0] == 1 and sulfur == 2:
            # No collisions in Table 3. Initial class indices persist.
            pl.DataFrame(
                {
                    "initial_nm": r["d"],
                    "particles_cm3": r["n"][0] * r["rho0"] * 1e-6,
                    "sulfate_mol_per_particle_after_two": r["S"][5],
                    "dry_nm_after_two": r["dry"][5],
                    "wet_um_third_top": r["wet"][6],
                }
            ).write_csv(output / f"boundary-{int(acid)}ppb.csv")
        for k, w in enumerate(order, 1):
            j = 2 * k
            yield dict(
                order="rising" if order[0] < 1 else "falling",
                cycle=k,
                w=w,
                hno3=acid,
                so2=sulfur,
                n=s.drops(r, j),
                whole=s.drops(r, j, whole=True),
                made_ppt=r["made"][j + 1] * s.MWA * 1e12,
            )


def edges(classes):
    """Shift the grid under a fixed continental spectrum."""
    knots, top, bottom = s.path((1.0, 0.2, 0.1), 150.0, s.base(0.9), t0=3600.0)
    shifts = np.arange(8) / 8
    cases = [
        s.case(
            *s.bins(s.CONT, classes, shift=x),
            hno3=g,
            so2=2.0,
            h2o2=0.5,
            knots=knots,
        )
        for x in shifts
        for g in (0.0, 1.0)
    ]
    out = s.run(cases, sorted([1.0, 3600.0] + top + bottom))
    for x, a, b in zip(shifts, out[::2], out[1::2], strict=True):
        yield dict(
            classes=classes,
            shift=x,
            whole=s.drops(b, 6, whole=True) - s.drops(a, 6, whole=True),
            smooth=s.drops(b, 6) - s.drops(a, 6),
        )


def native():
    """Compare wet diameters with the water-only Particula reference."""
    from particula.dynamics import parcel as pp

    d, n = s.bins([(1000, 30, 1.8)], 60, wing=6)
    for w, T in [(0.2, 273.15), (1.0, 285.0)]:
        times = np.linspace(0, 150 / w, 31)
        nat = pp.ParcelInitialState(
            d * 0.5e-9,
            n * 1e6,
            0.61,
            9e4,
            T,
            0.95 * s.es(T) * s.MWW / s.MWA / (9e4 - 0.95 * s.es(T)),
            (9e4 - 0.95 * s.es(T)) * s.MWA / (s.R * T),
        )
        ref = pp._cpu_reference(nat, pp._initial_radii(nat), times, w, True)
        r = s.run(
            [s.case(d, n, T=T, rh=0.95, insol=0.0, knots=((0, w),))], times
        )[0]
        yield dict(
            w=w,
            max_relative_error=np.abs(
                r["wet"] / (ref.wet_radius * 2e6) - 1
            ).max(),
        )


def ensemble(task, subset):
    """Use the frozen sample IDs for comparisons with the archive."""
    from ensemble import calculate

    ids = None
    if task not in ("screen", "broad"):
        table = {"matched": "matched", "retain": "matched", "off": "off"}.get(
            task, "refine"
        )
        with ZipFile(DATA) as archive, archive.open(table + ".csv") as stream:
            ids = set(pl.read_csv(stream)["id"])
    if subset:
        ids = set(subset) if ids is None else ids.intersection(subset)
        if not ids:
            raise ValueError("No requested IDs in this sample")
    return calculate(task, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "tasks",
        nargs="+",
        choices="anchor native edges33 edges160 screen broad matched retain fine shift step off".split(),
    )
    parser.add_argument("--ids", nargs="+", type=int)
    parser.add_argument(
        "--endpoint-acidity",
        action="store_true",
        help="Recompute speciation before oxidation and at each output.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as lib:
        os.environ["LIBDIR"] = lib
        subprocess.run(
            [
                "g++",
                *(["-DENDPOINT_ACIDITY"] if args.endpoint_acidity else []),
                "-O3",
                "-march=native",
                "-ffast-math",
                "-fno-finite-math-only",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(HERE / "cpu.cpp"),
                "-o",
                lib + "/cpu.so",
            ],
            check=True,
        )
        for task in args.tasks:
            rows = (
                edges(int(task[5:]))
                if task.startswith("edges")
                else {
                    "native": native,
                    "anchor": lambda: anchor(args.output),
                }.get(task, lambda: ensemble(task, args.ids))()
            )
            frame = pl.DataFrame(list(rows))
            frame.write_csv(args.output / (task + ".csv"))
            print(task, frame, flush=True)


if __name__ == "__main__":
    main()
