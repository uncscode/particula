"""Prepare hourly inputs from Xu et al., Zenodo 22008294 (CC BY 4.0)."""

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl


def prepare(raw, output):
    """Verify the three station CSVs and align their common observation hours.

    Args:
        raw: Directory of the original King Sejong Station HTDMA, SMPS and
            CCN files. Also accepts the historical names htdma, smps and ccn.
        output: Destination directory for inputs.npz, which contains the
            matched hourly timestamps, instrument grids and measured values.

    Raises:
        ValueError: An input digest, grid, or common-hour count differs
            from the pinned study record.
        OSError: An input cannot be read or the output cannot be written.
    """
    checks = {
        "htdma": "702bc563f2b3fde1990d569303dd6f9a",
        "smps": "63c4226af08879dd5ae473329989ab90",
        "ccn": "c720f0a9509508bb27d26065a40bf7cb",
    }
    originals = {
        "htdma": "KSJ HTDMA clean 20260319.csv",
        "smps": "KSJ SMPS clean 20260319.csv",
        "ccn": "KSJ CCN clean 20260731.csv",
    }
    paths = {}
    for name, expected in checks.items():
        path = raw / originals[name]
        paths[name] = path if path.exists() else raw / name
        with paths[name].open("rb") as fh:
            digest = hashlib.file_digest(fh, "md5").hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected checksum for {name}")

    def read(name):
        # The archive writes midnight as a date without a time component.
        stamp = pl.col("date")
        return pl.read_csv(paths[name], null_values=["NA", "NaN"]).with_columns(
            pl.when(stamp.str.len_chars() == 10)
            .then(stamp + " 00:00:00")
            .otherwise(stamp)
            .str.to_datetime("%Y-%m-%d %H:%M:%S")
            .alias("date")
        )

    growth = read("htdma").filter(
        pl.col("date").is_between(
            datetime(2023, 1, 24), datetime(2024, 2, 13), closed="left"
        )
    )
    spectra = read("smps").drop_nulls()
    counter = (
        read("ccn")
        .with_columns(
            sc=pl.col("cloud_sc").str.extract(r"([\d.]+)").cast(pl.Float64)
        )
        .pivot(on="sc", index="date", values="measured_CCN_number")
        .drop_nulls()
    )
    settings = sorted((c for c in counter.columns if c != "date"), key=float)
    groups = growth.group_by("date", "size").agg(
        pl.len(), pl.col("value").sum()
    )
    if not (groups["len"] == 351).all():
        raise ValueError("Expected 351 growth bins per hour and dry size")
    sizes = ["D035", "D050", "D075", "D110", "D165"]
    if sorted(groups["size"].unique()) != sizes:
        raise ValueError("Unexpected dry diameter grid")
    # Keep complete hours and retain the original growth-bin order within
    # each (date, size) pair, including repeated growth-factor coordinates.
    hours = (
        groups.filter(pl.col("value") > 0)
        .group_by("date")
        .len()
        .filter(pl.col("len") == len(sizes))
        .select("date")
        .join(spectra, on="date", how="semi")
        .join(counter, on="date", how="semi")
        .sort("date")
    )
    if hours.height != 373:
        raise ValueError("Unexpected number of matched hours")
    part = growth.join(
        hours, on="date", how="semi", maintain_order="left"
    ).sort("date", "size", maintain_order=True)
    archived = part["GF"].to_numpy().reshape(-1, 351)
    gf = archived[0]
    raw_pdf = part["value"].to_numpy().reshape(hours.height, len(sizes), 351)
    if not (
        (archived == gf).all()
        and np.all(np.diff(gf) >= 0)
        and np.min(raw_pdf) >= 0
    ):
        raise ValueError("Unexpected growth grid or distribution")

    def align(table):
        return hours.join(
            table, on="date", how="left", validate="1:1", maintain_order="left"
        ).drop("date")

    dates = hours["date"].to_numpy().astype("datetime64[s]")
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / "inputs.npz",
        dates=dates,
        sizes=np.array([35.0, 50.0, 75.0, 110.0, 165.0]),
        raw_pdf=raw_pdf,
        gf=gf,
        diam=np.array(spectra.drop("date").columns, dtype=float),
        density=align(spectra).to_numpy(),
        sc=np.array(settings, dtype=float),
        measured=align(counter).select(settings).to_numpy(),
    )
    print(
        len(hours),
        len(np.unique(dates.astype("datetime64[D]"))),
        "hours, local days",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.raw, args.output)
