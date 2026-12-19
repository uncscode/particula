"""Recompute the matrix sensitivity study from compact source tables."""

import argparse
import sys
from pathlib import Path

import accessibility
import assay
import berkeley
import bracket
import conditioning
import controls
import exposure
import field_checks
import isomers
import mobility
import modes
import numpy as np
import oil
import oracle
import paired
import panel
import particula
import peak
import polars as pl
import ramp
import scenarios
import scipy
import selection
import sheridan
import split
import surface
import water
from inputs import read_tables, write_tables
from native import native_checks

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "website/public/study-data/xie-matrix"


def bench(source):
    """Check the source numbers before simulating any uptake."""
    x = source["mixtures"]
    lines = assay.line_fits(source["colors"], x)
    assert source["peak_counts"]["above_623"].sum() == 251
    return {
        **assay.audit(source),
        "line_fits": lines,
        "triplicates": peak.replicate_limits(source["replicate_pixels"]),
        "oil_reference": peak.oil_reference(source),
        **oil.analyze(source["oil_inputs"]),
        **panel.panel_plumes(source),
        "tracer_cases": panel.targets(source),
        "isomers": isomers.predictions(source),
        "loadings": selection.loading_choices(source),
        **selection.select(source),
        **ramp.target(source),
        "peak_temperatures": peak.implied(x),
        "peak_intervals": peak.intervals(source),
        "reference_series": peak.stage_reference(source["reference"]),
        "mobility": mobility.test_mobility(source),
    }


def flights(source):
    """Compare the Sheridan profile with measurements on other flights."""
    results = sheridan.analyze(source)
    comparisons = field_checks.screen(source["warm"])
    return {
        **results,
        **comparisons,
        "berkeley_test": berkeley.urban(source["mixtures"], source["berkeley"]),
        "synthetic_descent": scenarios.synthetic_descent(
            results["sheridan_bins"]
        ),
    }


def chamber(source, lines, stock):
    """Include adverse bias, host physics and measurement failure cases."""
    x = source["mixtures"]
    k = 10 ** x.filter(pl.col("sample") == "W1c")["log_c"].item()
    return {
        "exposure_checks": exposure.validate_exposure(),
        "design_grid": exposure.choose_grid(k),
        "nominal": exposure.confirm(x),
        "faults": exposure.faults(x),
        "ports": controls.port_checks(),
        "odds": bracket.odds(source),
        "reciprocal": bracket.reciprocal(source),
        **accessibility.study(source),
        "viscosity_stress": accessibility.viscosity_stress(source),
        **conditioning.run(source),
        "preparation": conditioning.preparation(k),
        "split": split.split_test(k, oracle.match(k)),
        **bracket.describe(source),
        "diffusion_bounds": bracket.diffusion(source),
        "paired": paired.paired_grid(x),
        **paired.stress(x),
        "drift": controls.changing_rates(),
        "clamp": controls.cap_sensitivity(x),
        "crossover": controls.crossover(),
        "native": stock,
        "water": water.water_test(source, stock),
        "growth": water.growth_stress(source),
        "capacity": water.capacity_design(stock),
        "power": controls.robustness(stock),
        "choices": controls.candidates(source, lines),
        "surface": surface.challenge(x),
        "sites": surface.saturation(x),
    }


def package(tables):
    """Keep reduced observations and curves. Regenerate per-pass and grid traces."""
    excluded = {
        "passes",
        "bounds_grid",
        "edge_passes",
        "edge_kernels",
        "matched_seconds",
        "design_grid",
    }
    kept = {name: df for name, df in tables.items() if name not in excluded}
    kept["design_grid"] = tables["design_grid"].filter(
        (pl.col("alpha") == 1) & (pl.col("loss_min") == 10)
    )
    kept["matches"] = (
        tables["matched_seconds"]
        .group_by("control")
        .agg(pl.len(), pl.col("relative").median())
        .sort("control")
    )
    # Keep paired arm counts, identifiers and predictions for the primary score.
    kept["sugar_passes"] = (
        tables["passes"]
        .filter(pl.col("field") == "C6H10O5")
        .sort("day", "start_s")
    )
    # Plot all time points for the illustrated models and only the diagnostic
    # rows of grids that can be regenerated with --tables.
    w = pl.col("sample") == "W1c"
    kept["pulses"] = tables["pulses"].filter(
        (w & (pl.col("mass") == 5)) | pl.col("t_s").is_in([900.0, 3600.0])
    )
    kept["trajectories"] = tables["trajectories"].filter(
        w & pl.col("model").is_in(["literal", "blocked"])
    )
    kept["paired"] = tables["paired"].filter(
        w
        & (pl.col("alpha") == 1)
        & (pl.col("minutes") == 30)
        & (pl.col("window") == 5)
        & (pl.col("wall_b") == 5)
    )
    kept["later"] = tables["later"].filter(
        w & (pl.col("minutes") == 60) & (pl.col("wall") == 0)
    )
    kept["preparation"] = tables["preparation"].filter(
        (pl.col("n") == 96) & (pl.col("age_min").is_in([1.0, 15.0, 30.0]))
    )
    kept["split"] = tables["split"].filter(
        (pl.col("strip") == 2) & pl.col("seconds").is_in([300.0, 900.0])
    )
    for key in ("paired_faults", "diffusion_bounds"):
        kept.pop(key)
    return {k: kept[k] for k in sorted(kept)}


def check(tables):
    """Check independent scientific targets and confirm both success and failure."""
    p = tables["pulses"].filter(
        (pl.col("sample") == "W1c")
        & (pl.col("t_s") == 900)
        & (pl.col("mass") == 5)
    )
    assert p["escape"].max() - p["escape"].min() < 3e-5
    assert p["uptake"].max() - p["uptake"].min() > 0.3
    alt = tables["power"].filter(
        (pl.col("shared") == 0.01) & (pl.col("sample") == "F11")
    )
    assert alt.filter(pl.col("n") == 12)["lower"].item() < 0.8
    assert alt.filter(pl.col("n") == 16)["lower"].item() > 0.8
    assert alt["fp_upper"].max() < 0.05
    liquid = tables["fire_bootstrap"].filter(pl.col("field") == "C6H10O5")
    assert liquid["q025"].item() < 0 < liquid["q975"].item()
    sim = tables["plumes"].filter(
        (pl.col("sample") == "W1c") & (pl.col("change") == "baseline")
    )
    selected = tables["loadings"].filter(
        (pl.col("formula") == "C7H6O4")
        & (pl.col("temp") == 298)
        & (pl.col("low") == -3)
        & (pl.col("entry") == 0)
        & (pl.col("count") == 2)
        & (pl.col("scenario") == "chamber")
    )
    assert (
        selected["rank"].item() == 1 and 0.752 < selected["gap"].item() < 0.753
    )
    assert tables["triplicates"]["a_upper"].max() < 82
    screened = tables["rank_bounds"].filter(
        (pl.col("subset") == "initial")
        & (pl.col("temp") == 623)
        & (pl.col("exponent") == 0)
    )
    assert abs(screened["gain"].item() - 1.06801) < 0.0001
    switched = tables["conditioning"].filter(
        (pl.col("start") == "equal")
        & (pl.col("case") == "late")
        & (pl.col("n") == 96)
    )
    assert abs(switched["gap"].item() - 0.25291) < 0.0001
    start = tables["preparation"].filter(
        (pl.col("n") == 96)
        & (pl.col("age_min") == 30)
        & (pl.col("wall") == 0)
        & (pl.col("db") == 0)
        & (pl.col("switch_h") == 4)
    )
    assert abs(start["b"].item() - 0.221789) < 1e-4
    assert abs(start["gap"].item()) < 1e-7
    assert tables["mode_check"]["error"].abs().max() < 0.0002
    print(switched.write_csv())
    print(selected.write_csv(), screened.write_csv())
    print(sim.write_csv())
    print(tables["choices"].filter(pl.col("model") == "native").write_csv())
    print(
        "Table count",
        len(tables),
        "rows",
        sum(df.height for df in tables.values()),
    )


def main():
    """Replay on the CPU. --tables optionally retains full sensitivity diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=FILES / "source-data.zip"
    )
    parser.add_argument("--out", type=Path, default=FILES / "figure-data.zip")
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to retain the scientific checks.")
    print(
        "Python",
        sys.version,
        "Particula",
        particula.__version__,
        Path(particula.__file__).resolve(),
        flush=True,
    )
    print(
        "NumPy",
        np.__version__,
        "Polars",
        pl.__version__,
        "SciPy",
        scipy.__version__,
        flush=True,
    )
    source = read_tables(args.source)
    x = source["mixtures"]
    output = bench(source)
    print("Flight and urban comparisons", flush=True)
    output.update(flights(source))
    print("Pulses, radial mesh and dilution histories", flush=True)
    output.update(scenarios.pulse_tests(x))
    output["access_bias"] = bracket.access(output["pulses"], output["fits"])
    output["mesh"] = scenarios.mesh_tests(x)
    output.update(scenarios.plumes(x))
    print("Chamber assays", flush=True)
    output.update(chamber(source, output["line_fits"], native_checks()))
    output["mode_check"] = modes.verify(output["conditioning"])
    check(output)
    if args.tables:
        args.tables.mkdir(parents=True, exist_ok=True)
        for name, df in output.items():
            df.write_csv(args.tables / (name + ".csv"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export = package(output)
    write_tables(args.out, export)
    recovered = read_tables(args.out)
    for name, table in export.items():
        assert recovered[name].equals(table), name


if __name__ == "__main__":
    main()
