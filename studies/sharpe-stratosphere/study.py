"""Replay the Sharpe et al. measurement comparison and optical controls.

Run from the Particula checkout with the example commands on the data page.
The result archive contains tables only. Replotting needs no optical solver.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import particula
import polars as pl
import scipy
from aggregates import aggregate
from allocation import allocation_checks
from cells import alternate
from constraints import spectra
from design import Study
from evidence import DATA, HERE, reconstruct, selection, write_tables
from experiment import prospective
from geometry import laws, radial_optics, ratio_limits, small_core
from inverse import audit
from linkage import Library
from opportunities import opportunities
from pairing import compare
from projection import calibrated, challenge
from reclassify import audits
from reference import flight_spectra, reference_spectra
from stripes import composition
from transfer import evaluate
from whole import whole

from validation import detector, grids, numerical, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New ZIP file for the replay"
    )
    parser.add_argument(
        "--only",
        choices=[
            "field",
            "compact",
            "aggregate",
            "urban",
            "checks",
            "experiment",
            "audit",
            "all",
        ],
        default="all",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with checks enabled")
    if (
        args.output.resolve() == (DATA / "digitizations.zip").resolve()
        or args.output.exists()
    ):
        parser.error("Select a new output path")
    local = HERE.parents[1] / "particula"
    loaded = Path(particula.__file__).resolve()
    if local.is_dir() and loaded.parent != local.resolve():
        raise RuntimeError(f"Use Particula from {local}, got {loaded}")
    print(f"Particula {particula.__version__} from {loaded}", flush=True)
    print(
        f"NumPy {np.__version__}, SciPy {scipy.__version__}, Polars {pl.__version__}",
        flush=True,
    )
    start = monotonic()

    def note(label):
        print(f"{label} at {monotonic() - start:.1f} s", flush=True)

    def include(label):
        return args.only in ("all", label)

    tables = reconstruct()
    tables.update(selection(tables))
    if include("field"):
        tables.update(audit())
        note("field reconstruction")
    study = Study(tables)
    if include("field"):
        tables.update(laws(study))
        tables["ratios"] = ratio_limits(study)
    if include("compact"):
        study.primary()
        note("primary compact comparisons")
        study.measurement()
        note("measurement sensitivity")
        study.optics()
        tables.update(radial_optics(study))
        tables.update(compare(study.tables_out()["populations"]))
        note("optical sensitivity")
    if include("audit"):
        tables.update(whole(tables))
        tables.update(audits(tables))
        tables.update(opportunities(tables))
        tables["reference_spectra"] = reference_spectra()
        tables["flight_spectra"] = flight_spectra()
        note("integer populations and reclassification")
        if not study.spectra:
            study.spectra[550] = spectra(study.p, study.grid)
        composition(study)
        tables.update(allocation_checks(study, tables))
        note("EC fraction support")
    if include("aggregate"):
        tables.update(aggregate())
        tables.update(alternate(study))
        tables.update(Library(study).evaluate())
        note("aggregate comparison")
    if include("urban"):
        tables.update(evaluate())
        note("urban tests")
    if include("experiment"):
        tables.update(prospective())
        tables["challenge"] = challenge()
        tables["calibration"] = calibrated(tables["challenge"])
        note("reference experiment")
    if include("checks"):
        if not study.spectra:
            study.spectra[550] = spectra(study.p, study.grid)
        tables.update(numerical())
        tables["quasistatic"] = small_core()
        weights(study)
        grids(study)
        note("numerical sensitivity")
        tables.update(detector(study))
        note("detector response")
    if study.rows:
        tables.update({k: v for k, v in study.tables_out().items() if v.height})
    for name, t in tables.items():
        assert t.height and t.width and t.columns
        for col in t.columns:
            if t[col].dtype.is_float():
                assert t[col].drop_nulls().is_finite().all(), (name, col)
    write_tables(args.output, tables)
    note(f"wrote {len(tables)} tables to {args.output}")


if __name__ == "__main__":
    main()
