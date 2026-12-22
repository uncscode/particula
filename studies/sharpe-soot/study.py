"""Reproduce the Sharpe soot study in stages. See the study data page.

Use Python 3.12+ from the repository root with PYTHONPATH set to the
checkout. The analysis is CPU-only. The redraw has a separate entry point.
"""

import argparse
import os
from pathlib import Path
from zipfile import ZipFile

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "POLARS_ASYNC_THREAD_COUNT",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = ROOT / "website/public/study-data/sharpe-soot"


def check_import():
    """Guard against an editable installation pointing at a different tree."""
    import particula

    expected = ROOT / "particula/__init__.py"
    print("Particula", particula.__version__, particula.__file__, flush=True)
    if Path(particula.__file__).resolve() != expected:
        raise ImportError("Set PYTHONPATH to this checkout")


def unpack(out, bundles):
    """Extract the small, named study tables, never arbitrary archive paths."""
    for bundle in bundles:
        with ZipFile(DOWNLOADS / bundle) as z:
            for name in z.namelist():
                if Path(name).name != name or not name.endswith(".csv"):
                    raise ValueError(f"Unexpected member {name}")
                (out / name).write_bytes(z.read(name))


def reconstruct(sources, cache, out, fetch):
    """Open the full public records to reproduce the derived input tables."""
    import archive
    import budget
    import channel
    import columns
    import digitize
    import extra_band
    import fields
    import footprint
    import furnace
    import hopkins
    import loss
    import mapped
    import oxygen_controls
    import polars as pl
    import provenance
    import rays
    import references
    import response
    import seeds
    import transfer
    import wildfire

    provenance.verify(sources, fetch)
    raw = cache / "raw"
    archive.extract(cache, raw, fetch)
    digitize.digitize(sources, out)
    hopkins.main(sources, out)
    seeds.extract(sources, out)
    loss.extract(sources, out)
    references.jumps(sources, out)
    references.trace(sources, out)
    references.mobility(raw, out)
    references.laboratory(sources, out)
    furnace.high_power(sources, out)
    wildfire.extract(sources, out)
    fields.analyze(raw, out)
    transfer.matched_rate(raw, out)
    transfer.compare_spectra(sources, out)
    transfer.regional(out, out)
    columns.extract(raw, out)
    channel.analyze(raw, out)
    oxygen_controls.analyze(out, out)
    response.analyze(out, out)
    pl.DataFrame(list(budget.literal(out))).write_csv(out / "literal.csv")
    rays.extract(raw, out)
    rays.run(out, out)
    footprint.run(raw, out)
    footprint.selected(raw, out)
    mapped.summaries(raw, out)
    extra_band.archive(raw, out)
    mapped.mixture_limits(raw, out, out)


def analyze(out, profiles_enabled):
    """Run the spectral fits, Particula calculations and chamber controls."""
    import budget
    import comparisons
    import controls
    import design
    import diagnostics
    import followup
    import furnace
    import loss
    import population
    import spectra
    import transfer
    import wildfire

    spectra.analyze(out, out)
    loss.test_series(out, out)
    controls.run(out, out)
    transfer.decisions(out, out)
    d, f = budget.run(out, out)
    comparisons.run(out, out, f)
    design.run(out, out, d, f)
    population.run(out, out, d, f)
    followup.run(out, out, d, f)
    diagnostics.run(out)
    wildfire.run(out, out, d, f)
    furnace.run(out, out)
    print(
        f"Object 7, d={d:.6f} nm and conditional fraction {f:.8f}", flush=True
    )
    if profiles_enabled:
        import ablation
        import profiles
        import stress

        profiles.analyze(out, out)
        stress.refit(out, out)
        ablation.run(out, out)


def dipoles(exe, out):
    """Run each required incidence once in the separate ADDA executable."""
    import depth
    import polars as pl
    import reduction

    table = pl.read_csv(out / "depth.csv")
    depth.run(exe, table, "sphere", out / "sphere.csv")
    for key in reduction.STAGES:
        depth.run(exe, table, key, out / reduction.paths(key))
    reduction.run(out, out)


def main():
    """Select a calculation without implicit downloads or remote services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["analyze", "raw", "dipoles"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--adda", type=Path)
    parser.add_argument("--profiles", action="store_true")
    args = parser.parse_args()
    check_import()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "analyze":
        unpack(out, ["source-data.zip"])
        analyze(out, args.profiles)
    if args.stage == "raw":
        if not args.sources or not args.cache:
            parser.error("raw requires --sources and --cache directories")
        reconstruct(args.sources, args.cache, out, args.fetch)
        analyze(out, True)
        import stress

        stress.blanks(args.cache / "raw", out)
    if args.stage == "dipoles":
        if not args.adda:
            parser.error("dipoles requires --adda path/to/adda")
        if not (out / "depth.csv").is_file():
            unpack(out, ["source-data.zip"])
        dipoles(args.adda.resolve(), out)


if __name__ == "__main__":
    main()
