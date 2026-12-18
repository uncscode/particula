"""Reproduce the dry representation inventory outside routine tests."""

import argparse
import csv
import hashlib
import platform
from pathlib import Path

import continuum
import finite_box
import numpy as np
import particula
import scipy
import statistical

ROOT = Path(__file__).resolve().parents[2]
G2 = ROOT / "studies/sd-g2"
INPUTS = {
    "metrics.csv": (
        "2e0de7c4ad058dbf491076fee32b74fb1f5b74eb59f47608a838428fc8ba2ec9"
    ),
    "regime.csv": (
        "5447df16d459c67256dede4321cad115f0193c3c6a74fae7bdc6f8ce55cdceee"
    ),
    "finite_box.py": (
        "1ed5a51c4c00a5a630ddfe723f3f3a2aa63334747735f530be16d7b6aad4ff34"
    ),
}


def check_sources():
    """Refuse a different installation or a different physical cohort."""
    if (
        Path(particula.__file__).resolve().parent != ROOT / "particula"
        or Path(finite_box.__file__).resolve() != G2 / "finite_box.py"
    ):
        raise RuntimeError("use the repository and G2 source paths")
    for name, digest in INPUTS.items():
        if hashlib.sha256((G2 / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed G2 input: {name}")


def saved():
    """Inventory the fine schedules without resampling the original paths."""
    with (G2 / "metrics.csv").open() as source:
        fine = [
            r for r in csv.DictReader(source) if int(r["passes"]) in (32, 64)
        ]
    if len(fine) != 360 or any(
        r["disposition"] != "inside"
        or not -float(r["tolerance"])
        <= float(r["low"])
        <= float(r["high"])
        <= float(r["tolerance"])
        for r in fine
    ):
        raise ValueError("incomplete or failed mean comparison")
    with (G2 / "regime.csv").open() as source:
        for r in csv.DictReader(source):
            w, p, n = (int(r[key]) for key in ("weight", "passes", "n"))
            if p not in (32, 64):
                continue
            pairs = 8192 // w // 2
            # End-of-path active counts bound every earlier pass from below.
            lower = pairs + (p - 1) * (int(r["min_final_slots"]) // 2)
            for a in fine:
                arm = int(a["weight"]), int(a["passes"])
                if arm != (w, p) or a["field"] != "number":
                    continue
                yield (
                    w,
                    p,
                    n,
                    a["t_s"],
                    a["reference"],
                    a["mean"],
                    a["se"],
                    a["error"],
                    a["low"],
                    a["high"],
                    pairs,
                    lower,
                    pairs * p,
                    r["events"],
                    r["unequal"],
                    r["mean_omitted"],
                )


def bins():
    """Separate grid, time and domain changes at fixed physical duration."""
    for kind in ("discrete", "continuous_pdf"):
        for resolution, upper, steps in (
            (16, 3, 64),
            (32, 3, 64),
            (64, 3, 64),
            (64, 3, 16),
            (64, 3, 32),
            (64, 2.5, 64),
            (64, 3.5, 64),
        ):
            yield from continuum.run(kind, resolution, upper, steps)


def write(path, header, rows, expected):
    """Require the full finite matrix before writing a CSV."""
    rows = list(rows)
    if (
        len(rows) != expected
        or any(len(row) != len(header.split()) for row in rows)
        or not np.isfinite(np.array([r[1:] for r in rows], dtype=float)).all()
    ):
        raise ArithmeticError(f"invalid record for {path}")
    with path.open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def main(output):
    """Write three tables in a new folder without modifying the evidence."""
    check_sources()
    print(
        platform.python_version(),
        particula.__version__,
        np.__version__,
        scipy.__version__,
    )
    output.mkdir()
    write(
        output / "finite.csv",
        "weight passes paths t_s reference mean se error low high first_pairs "
        "path_pairs_lower_40s path_pairs_upper_40s cohort_events_40s "
        "cohort_unequal_40s mean_omitted_40s",
        saved(),
        12,
    )
    shapes = ((False, 2), (True, 4), (True, 8), (True, 32))
    write(
        output / "statistical.csv",
        "case capacity intervals cohorts upper_pairs reference_per_s "
        "loss_per_s "
        "rate_error fit_second flank_second total_second",
        (row for options in shapes for row in statistical.run(*options)),
        16,
    )
    write(
        output / "continuum.csv",
        "kind resolution upper steps t_s number_m-3 area_m-1 volume_fraction "
        "volume_second_m3 number_error area_error volume_error second_error",
        bins(),
        42,
    )
    print("Complete dry inventory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="new directory for the results"
    )
    main(parser.parse_args().output)
