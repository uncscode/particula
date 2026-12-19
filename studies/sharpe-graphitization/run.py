"""Recalculate the study offline from the source-data archive."""

import argparse
from pathlib import Path

import cooled
import dilute
import inversion
import number
import numpy as np
import particula as par
import plateau
import polars as pl
import shrinkage
import sign
import spectra
import split_feed
import tube
from heating import Pathway, histories
from tables import DATA, read, write

STEPS = 384


def analyze(source):
    """Return the complete set of saved comparisons and validation summaries."""
    print("Particula", par.__version__, par.__file__, flush=True)
    print("Reading", source, flush=True)
    results = shrinkage.ranges(source)
    results.update(shrinkage.ordering(source))
    results.update(spectra.spectral_limits(source))
    results.update(spectra.matched_signals(source))
    results["selection"] = spectra.selection(
        results["limits"], results["bands"], results["fields"]
    )
    results.update(inversion.equality(source))
    results.update(inversion.perturbations(source, results["fields"]))
    results.update(
        budget=inversion.budget(source),
        shape=spectra.shape_check(source),
        core_screen=spectra.screen(source),
    )
    print("Testing a volume plateau", flush=True)
    results["plateau"] = plateau.test(source, STEPS)
    results["fast_check"] = pl.DataFrame([plateau.accuracy(results["plateau"])])
    rate = results["plateau"]["rate"].max()
    results.update(
        histories(source, Pathway("bulk", 0.10, 0.60, bulk=rate), steps=STEPS)
    )
    print("Testing whether vapor can reproduce all three readings", flush=True)
    results["number"] = number.matches(results["plateau"])
    results["collisions"] = number.collisions(results["number"])
    print("Refitting after cooling", flush=True)
    results["cooled"] = cooled.fit_cooling(results["number"])
    results["stress"] = cooled.stress(results["cooled"])
    results["power"] = cooled.power(results["cooled"])
    results["purity"] = cooled.classification(results["cooled"])
    print("Testing size-dependent composition and a single inlet", flush=True)
    results.update(split_feed.scan(results["number"]))
    results["null"] = pl.concat([cooled.trials(), cooled.trials(cooled.SPLIT)])
    print("Testing reversal under changes in material properties", flush=True)
    results["sign"] = sign.sensitivity(results["number"])
    results["dilute"] = dilute.compare(
        results["number"], results["composition"]
    )
    results["dilute_trials"] = dilute.challenge()
    print("Testing laminar flow with radial vapor exchange", flush=True)
    results["tube"] = tube.sweep(results["number"])
    results["tube_temperature"] = tube.temperature_sweep(
        results["number"], results["composition"], results["split"]
    )
    check(source, results)
    return results


def check(source, tables):
    """Verify sample membership and the headline comparisons."""
    assert read(source, "pairs").height == 19
    assert read(source, "coverage")["coverage"].sum() == 7
    triplet = number.target(tables["plateau"])
    primary = cooled.reference_pair(tables["cooled"])
    assert primary["reject"] and 0.116 < primary["difference"] < 0.118
    print("Cooled mass difference", primary["difference"])
    assert tables["null"]["refinement"].max() < 1e-4
    # The two protocols admit different mixtures at the same loading.
    for experiment, expected in (
        ("size", [439, 453, 485]),
        ("temperature", [443, 469, 500]),
    ):
        trials = tables["null"].filter(pl.col("experiment") == experiment)
        np.testing.assert_array_equal(
            trials.sort("loading")["eligible"].to_numpy(), expected
        )
    split = tables["split"].row(0, named=True)
    assert split["reject"] and 0.137 < split["difference"] < 0.139
    assert tables["composition"]["tv"].min() > 0.08
    print("Temperature contrast", split)
    example = (
        tables["dilute"]
        .filter(
            (pl.col("case") == "conversion")
            & (pl.col("loading") == 5)
            & (pl.col("wall") == 0)
        )
        .row(0, named=True)
    )
    print("Without separator", example)
    assert example["reject"] and example["difference"] > 0.1
    assert tables["dilute_trials"]["refinement"].max() < 1e-4
    tube.check(tables["tube"], tables["cooled"])
    assert tables["refinement"]["difference_mass"].max() < 1e-4
    assert tables["refinement"]["difference_d_nm"].max() < 0.01
    assert tables["refinement"]["inventory_error"].max() < 2e-12
    # Check separation of equal-track means under reading error.
    for t in (200, 389):
        means = tables["ranges"].filter(
            (pl.col("temp_c") == t)
            & (pl.col("power") == 3)
            & (pl.col("error") == 0.025)
        )
        x1 = means.filter(pl.col("sample") == "X1")["upper"].max()
        x2 = means.filter(pl.col("sample") == "X2")["lower"].min()
        assert x1 < x2
        print(f"{t} °C, X1 upper {x1:.4f}, X2 lower {x2:.4f}")
    fast = tables["plateau"].filter(
        (pl.col("case") == "primary")
        & (pl.col("diameter_nm") == 0)
        & (pl.col("rise") == 0.2)
        & (pl.col("seconds") >= 0.9)
    )
    assert max(abs(fast["relative"] - 1.0)) < 0.008
    target = fast.filter(pl.col("seconds") == 3.1).sort("path")
    np.testing.assert_allclose(
        target["remaining"].to_numpy(), 0.46, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        target["product"].to_numpy(), [0.36, 0.0], atol=1e-8, rtol=0
    )
    print(
        "Maximum relative departure in the fast comparison",
        max(abs(fast["relative"] - 1.0)),
    )
    values = tables["number"].filter(
        (pl.col("wall") == 0)
        & (pl.col("multiple") == 1)
        & (~pl.col("equal_mass"))
    )
    for model in ("evaporation", "conversion"):
        v = values.filter(pl.col("path") == model).sort(
            "diameter_nm", "seconds"
        )
        np.testing.assert_allclose(
            v["mass"].to_numpy(), triplet, atol=1e-8, rtol=0
        )
        assert v["gross"].max() > 0.01
        print(model, v["inert"][0], v["saturation"][0], v["mass"].to_list())
    control = tables["number"].filter(
        (pl.col("wall") == 0)
        & (pl.col("multiple") == 1)
        & pl.col("equal_mass")
        & (pl.col("diameter_nm") == 200)
    )
    assert control["mass"].max() - control["mass"].min() > 0.16
    diluted = (
        tables["number"]
        .filter(
            (pl.col("wall") == 0)
            & (pl.col("multiple") == 0.125)
            & (~pl.col("equal_mass"))
            & (pl.col("diameter_nm") == 400)
            & (pl.col("seconds") == 0.9)
        )
        .sort("path")
    )
    large = diluted["mass"].to_numpy()
    np.testing.assert_allclose(
        large, [0.625564771, 0.464175356], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        diluted["loading"].to_numpy(), values["loading"].min(), rtol=1e-12
    )
    print("Diluted 400 nm retention gap", large[0] - large[1])
    print(
        "Post-edge ratio, X2",
        tables["fields"].filter(
            (pl.col("sample") == "X2") & (pl.col("group") == "pool")
        )["post_factor"][0],
    )


def compact(results):
    """Enclose reading variants and export the plotted values."""
    plots = results.copy()
    plots["ranges"] = (
        results["ranges"]
        .group_by("sample", "temp_c", "error", "power", maintain_order=True)
        .agg(
            pl.col("count").first(),
            pl.col("distinct").min().alias("min_lines"),
            pl.col("distinct").max().alias("max_lines"),
            pl.col("extrema_lower").min(),
            pl.col("extrema_upper").max(),
            pl.col("lower").min(),
            pl.col("upper").max(),
        )
    )
    plots["plateau"] = results["plateau"].filter(
        (pl.col("diameter_nm") == 0)
        | ((pl.col("rise") == 0.2) & (pl.col("case") == "primary"))
    )
    plots["offsets"] = results["offsets"].filter(
        (pl.col("p0") * 10 % 1 < 1e-8)
        | ((pl.col("p0") > 0.381) & (pl.col("p0") < 0.383))
    )
    # Both sign-map slices at the two durations. The optional full
    # archive keeps the Cartesian product across all four parameters.
    energy = results["number"].filter(pl.col("path") == "conversion")[
        "activation"
    ][0]
    plots["sign"] = results["sign"].filter(
        ((pl.col("alpha") == 0.01) & (pl.col("multiple") == 1.0))
        | ((pl.col("enthalpy") == 100000.0) & (pl.col("activation") == energy))
    )
    return plots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "source-data.zip")
    parser.add_argument("--output", type=Path, default=DATA / "figure-data.zip")
    parser.add_argument(
        "--full", type=Path, help="Optional unabridged checks ZIP"
    )
    args = parser.parse_args()
    results = analyze(args.source)
    if args.full:
        write(args.full, results)
    write(args.output, compact(results))
    print("Wrote", args.output)
