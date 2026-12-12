"""Propagate finite plotted diameter resolution and common starting-size uncertainty."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Native tick centers (pixels) and their vacuum aerodynamic diameters (nm), Figure S4.
AXES = {
    "pinene": (97, 686, 100, 300),
    "ocimene": (820, 1410, 150, 400),
    "caryophyllene": (96, 685, 100, 300),
    "farnesene": (820, 1410, 100, 250),
}
READ_ERROR = 2 / 498.5  # Two vertical Figure 4 pixels in volume fraction.


def estimate(out, data_root=ROOT):
    peaks = pl.read_csv(data_root / "uncertainty/peaks.csv")
    obs = pl.read_csv(data_root / "sources/observations.csv").filter(rh="wet")
    match = pl.read_csv(data_root / "sources/time_verification.csv").filter(
        rh="wet"
    )
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for (name,), spectra in peaks.sort(
        "precursor", maintain_order=True
    ).group_by("precursor", maintain_order=True):
        x0, x1, d0, d1 = AXES[name]
        scale = (d1 - d0) / (x1 - x0)
        diameter = lambda x: d0 + (x - x0) * scale
        start = spectra.filter(spectrum_min=0).row(0, named=True)
        ref = diameter(start["peak_x_px"])
        for pt in obs.filter(precursor=name).iter_rows(named=True):
            matching = match.filter(
                precursor=name, figure4_time_min=pt["time_min"]
            ).row(0, named=True)
            age = (
                int(matching["compatible_legend_times_min"])
                if matching["status"] == "unique"
                else -1
            )
            sample = spectra.filter(spectrum_min=age)
            reason = (
                "paired"
                if len(sample)
                else ("peak obscured" if age >= 0 else matching["status"])
            )
            for label, multiple in [
                ("pixels_only", 0.0),
                ("half_bin", 0.5),
                ("full_bin", 1.0),
            ]:
                # One native image pixel for the peak position, plus the selected
                # fraction of the local distance between adjacent spectral samples.
                def width(row):
                    return scale * (
                        1.0
                        + multiple
                        * abs(row["peak_x_px"] - row["adjacent_x_px"])
                    )

                a, b = ref - width(start), ref + width(start)
                vlow = max(0.0, pt["vfr"] - READ_ERROR)
                vhigh = min(1.0, pt["vfr"] + READ_ERROR)
                sample_d = lo = hi = slo = shi = np.nan
                if len(sample):
                    row = sample.row(0, named=True)
                    sample_d = diameter(row["peak_x_px"])
                    lo, hi = sample_d - width(row), sample_d + width(row)
                    slo, shi = (lo / b) ** 3, (hi / a) ** 3
                results.append(
                    (
                        name,
                        pt["initial_diameter_nm"],
                        pt["time_min"],
                        age,
                        reason,
                        label,
                        pt["vfr"],
                        vlow,
                        vhigh,
                        ref,
                        a,
                        b,
                        sample_d,
                        lo,
                        hi,
                        slo,
                        shi,
                        np.fmin(slo, vlow),
                        np.fmax(shi, vhigh),
                    )
                )
    cols = "precursor diameter_nm time_min spectrum_min status resolution observed figure_low figure_high d0_nm d0_low d0_high dt_nm dt_low dt_high spectrum_low spectrum_high read_low read_high".split()
    df = pl.DataFrame(results, schema=cols, orient="row")
    df.with_columns(
        pl.col(pl.Float64)
        .fill_nan(None)
        .map_elements("{:.12g}".format, return_dtype=pl.String)
    ).write_csv(out / "read_bounds.csv")
    overnight = df.filter(pl.col("time_min") > 900, resolution="half_bin")
    assert len(overnight) == 5 and (overnight["status"] == "paired").all()
    assert (overnight["read_low"] < overnight["observed"]).all() and (
        overnight["read_high"] > overnight["observed"]
    ).all()
    # Original wet spectra were displayed independently on a second, lower-resolution rendering.
    reread = pl.read_csv(data_root / "sources/peak_check.csv").filter(rh="wet")
    for row in reread.iter_rows(named=True):
        rr = (
            overnight.filter(precursor=row["precursor"])
            .sort("time_min")
            .row(-1, named=True)
        )
        assert rr["read_low"] <= row["volume_ratio"] <= rr["read_high"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=HERE / "results")
    estimate(cli.parse_args().out)
