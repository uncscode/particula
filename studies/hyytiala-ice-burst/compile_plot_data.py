"""Compile just the marks shown in the published figures from a study replay."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = (
    HERE.parents[1]
    / "website/public/study-data/hyytiala-ice-burst/plot-data.zip"
)


def read(path):
    """Read the named columns from a replay table."""
    with path.open() as stream:
        return list(csv.DictReader(stream))


def add_csv(archive, name, header, rows):
    """Store a CSV with stable formatting, timestamps and permissions."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    archive.writestr(
        info, buffer.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=9
    )


def compile_archive(results, output):
    """Select the measured and modeled values used by the three figures."""
    # Import the same WGS84 gate sampler used in the scientific reconstruction.
    sys.path.insert(0, str(results / "wind-radar"))
    from wind_test import TARGET, make_sampler

    curves = read(results / "autodiff/flux.csv")
    full = {
        int(r["start"]): r
        for r in curves
        if r["setting"] == "central"
        and r["split"] == "blocked"
        and r["model"] == "flex_source"
    }
    hidden = {
        int(r["start"]): r
        for r in curves
        if r["setting"] == "central"
        and r["split"] == "peak_gap"
        and r["model"] == "flex_source"
    }
    times = [
        r
        for r in read(results / "autodiff/timing-flux.csv")
        if r["split"] == "blocked"
        and r["model"] == "AD_smooth"
        and float(r["min_scale"]) == 0.25
        and float(r["max_scale"]) == 2.5
        and int(r["fit_end"]) == 160
        and int(r["start"]) >= 20
    ]
    flux = []
    for r in times:
        k = int(r["start"])
        np.testing.assert_allclose(
            float(full[k]["observed"]), float(r["observed"])
        )
        flux.append(
            [
                870 + k,
                r["observed"],
                r["predicted"],
                full[k]["predicted"],
                hidden[k]["predicted"] if 70 <= k <= 100 else "",
            ]
        )
    knots = {}
    for r in read(results / "autodiff/parameters.csv"):
        if r["split"] == "blocked" and r["model"] == "flex_source":
            knots[r["setting"]] = np.array(json.loads(r["parameters"])) * 55

    with np.load(results / "wind-radar/cband.npz") as sector:
        i = np.argmin(abs(sector["time"] - 940))
        sample = make_sampler(sector)
        raster = [
            (
                east,
                north,
                round(float(sample(i, 1000 * east, 1000 * north)[0]), 3),
            )
            for north in range(-18, 7)
            for east in range(-10, 13)
        ]
    coords = next(
        r
        for r in read(results / "wind-radar/upwind-crossings.csv")
        if r["wind"] == "lower_offset_fades"
        and r["speed_quantile"] == "0.5"
        and r["ground_start"] == "955"
    )
    medians = [
        (r["wind"], r["population"], r["range_median_km"])
        for r in read(results / "wind-radar/camera-crossings.csv")
        if r["phase"] == "peak"
    ]
    with np.load(results / "spectra/slow-echo-fields.npz") as radar:
        j = np.argmin(abs(radar["height_m"] - TARGET))
        m = radar["minute"]
        power = [
            (b, float(radar["excess_h"][(m >= b) & (m < b + 5), j].mean()))
            for b in range(890, 1020, 5)
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as z:
        add_csv(
            z,
            "ground-flux.csv",
            [
                "start_utc_min",
                "measured",
                "constant_yield",
                "variable_supply",
                "peak_withheld",
            ],
            flux,
        )
        add_csv(
            z,
            "release-yield.csv",
            ["release_utc_min", "central", "half_depth", "long_transit"],
            zip(
                range(870, 1030, 10),
                knots["central"],
                knots["half_depth"],
                knots["slow"],
                strict=True,
            ),
        )
        add_csv(
            z, "radar-grid.csv", ["east_km", "north_km", "measured_dbz"], raster
        )
        add_csv(
            z,
            "crossings.csv",
            ["class", "east_km", "north_km"],
            [
                (k, coords[k + "_e_km"], coords[k + "_n_km"])
                for k in ("parent", "crystal")
            ],
        )
        add_csv(
            z,
            "radar-echo.csv",
            ["start_utc_min", "measured_excess_mm6_m3"],
            power,
        )
        add_csv(
            z,
            "peak-distances.csv",
            ["wind", "population", "range_median_km"],
            medians,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--output", type=Path, default=ARCHIVE)
    args = p.parse_args()
    compile_archive(args.results.resolve(), args.output)
