"""Rebuild the compact Xie and Sheridan measurement files from original downloads."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import polars as pl

WORKBOOK = "2026_Xie_PNAS_matrix_effects_dataset.xlsx"
BOOK_HASH = "96f776b99e8eadb16f7f6322185f985cd46e0426498c2ae5d501c69d6a847545"
# Xie SI Table S2 in sample order. Use the published 4.07 in the main test.
PURE = pl.DataFrame(
    {
        "sample": list(range(1, 15)),
        "log_c": [
            3.9,
            4.1,
            3.7,
            4.4,
            4.1,
            4.2,
            4.5,
            3.9,
            4.0,
            4.1,
            4.1,
            4.0,
            4.1,
            4.0,
        ],
        "h_kj_mol": [
            85.7,
            86.8,
            91.0,
            81.0,
            83.0,
            83.0,
            82.0,
            90.0,
            85.0,
            87.0,
            89.0,
            90.0,
            89.0,
            91.0,
        ],
        "ramp_k_min": [100, 50] + [70] * 12,
        "mass_as_printed_mg": [
            0.5,
            0.5,
            0.5,
            0.4,
            0.3,
            0.2,
            0.1,
            0.375,
            0.375,
            0.375,
            5.0,
            2.5,
            1.25,
            0.5,
        ],
    }
)
MERGE = "Time_Start Static_Air_Temp Static_Pressure Relative_Humidity RHw_DLH fire_id transect_number smoke_age_corr CO_DACOM OA_PM1_AMS C6H10O5 BC_mass_90_550_nm BC_Dilution_Flag CH3CN_NOAAUIOPTR HCN_NOAAUIOPTR C2H6_CAMS".split()
EESI = "Time_Start C6H10O5 C6H10O5_prec C6H10O5_LLOD StdToVol_EESI".split()


def write_tables(target: Path, tables: dict[str, pl.DataFrame]):
    """Write deterministic UTF-8 CSVs, preserving float precision."""
    with ZipFile(target, "w") as z:
        for name, data in sorted(tables.items()):
            z.writestr(
                ZipInfo(name + ".csv"),
                data.write_csv(),
                compress_type=ZIP_DEFLATED,
                compresslevel=9,
            )
    with ZipFile(target) as z:
        assert z.testzip() is None


def sheet_rows(path: Path):
    """Join by sheet row and cell letters. Sparse rows cannot shift fields."""
    with ZipFile(path) as z:
        strings = [
            "".join(a.itertext())
            for a in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet2.xml")).find(
            "{*}sheetData"
        )
    for row in sheet:
        cells = {}
        for cell in row:
            letter = re.sub(r"[0-9]+$", "", cell.get("r"))
            val = cell.findtext("{*}v")
            cells[letter] = strings[int(val)] if cell.get("t") == "s" else val
        cells["sheet_row"] = row.get("r")
        yield cells


def workbook(path: Path):
    """Select the formula rows underlying Figure 2A."""
    selected = []
    for cells in sheet_rows(path):
        if cells.get("E") != "C6H10O5" or cells["B"][0] not in "BWF":
            continue
        selected.append(
            (
                int(cells["sheet_row"]),
                int(cells["A"]),
                cells["B"],
                cells["C"],
                cells["D"],
                *[float(cells[k]) for k in ("J", "K", "Z", "AA", "AB")],
            )
        )
    df = pl.DataFrame(
        selected,
        orient="row",
        schema="sheet_row line_id sample name substrate mass_Da xi h_kj_mol log_p log_c".split(),
    )
    assert df.height == df["sample"].n_unique() == 13
    assert np.allclose(
        df["log_p"].to_numpy()
        + np.log10(1e6 * df["mass_Da"].to_numpy() / (8.3145 * 298)),
        df["log_c"].to_numpy(),
        atol=0.001,
    )
    return df


def icartt(path: Path, fields: list[str], lo=92200, hi=92999):
    """Read named 1 Hz columns, excluding all declared fill and limit flags."""
    values = []
    with path.open(encoding="latin-1") as stream:
        n, fmt = map(int, next(stream).split(","))
        assert fmt == 1001
        header = [next(stream) for _ in range(n - 1)]
        labels = [s.strip() for s in header[-1].split(",")]
        idx = [labels.index(name) for name in fields]
        assert all(labels.count(name) == 1 for name in fields)
        assert all(float(a) == 1 for a in header[9].split(","))
        for line in stream:
            if not line.strip():
                continue
            t = float(line.partition(",")[0])
            if lo <= t < hi:
                row = line.split(",")
                assert len(row) == len(labels)
                values.append(
                    [x if (x := float(row[j])) > -7000 else None for j in idx]
                )
    df = pl.DataFrame(
        values, orient="row", schema=fields, infer_schema_length=None
    )
    assert df.height == df["Time_Start"].n_unique()
    return df.sort("Time_Start")


def read_tables(target):
    """Load a study archive without extracting any files."""
    with ZipFile(target) as z:
        assert z.testzip() is None
        return {
            name[:-4]: pl.read_csv(z.open(name), infer_schema_length=None)
            for name in z.namelist()
        }


def clipped(data):
    """Retain possible 12 s passes and complete background and lag flanks."""
    key = "fire_id transect_plume_number transect_number transect_type".split()
    t = data["Time_Start"].to_numpy()
    assert np.all(np.diff(t) == 1)
    groups = (
        data.with_row_index("id")
        .filter(pl.col("Smoke_flag") == 1)
        .drop_nulls(key)
        .partition_by(key)
    )
    mask = np.zeros(len(t), bool)
    eligible = np.zeros(len(t), bool)
    for group in groups:
        idx = group["id"].to_numpy().astype(int)
        a, b = t[idx[0]], t[idx[-1]] + 1
        if b - a != idx.size or len(idx) < 12:
            continue
        if (
            group["Static_Air_Temp"].max() is None
            or group["Static_Air_Temp"].max() + 273.15 < 293
        ):
            continue
        eligible[idx] = True
        mask |= (t >= a - 64) & (t < b + 64)
    # Keep the original smoke/background flag even where truncated passes
    # overlap a retained window. Do not let truncated groups become eligible.
    return data.with_columns(
        pl.when(pl.Series(eligible))
        .then(pl.col("transect_number"))
        .otherwise(None)
        .alias("transect_number")
    ).filter(pl.Series(mask))


def build(root: Path, target: Path):
    """Select and verify the source rows. Supply original Earthdata filenames."""
    import isomers
    import oil
    import panel
    from assay import CENTERS, EDGE, sample_colors
    from berkeley import OBS
    from crossings import COV, TARGETS, measure
    from mobility import descriptor
    from peak import replicate_pixels, summarize, visible_maxima
    from ramp import control_pixels
    from sheridan import FIG3

    flights = pl.read_csv(Path(__file__).with_name("granules.csv"))
    files = flights["filename"].to_list()
    for name, expected in [
        (WORKBOOK, BOOK_HASH),
        *zip(files, flights["sha256"], strict=True),
    ]:
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
    merge = icartt(root / files[0], MERGE)
    inst = icartt(root / files[1], EESI)
    df = merge.join(inst, on="Time_Start", how="left", validate="1:1")
    assert np.array_equal(df["Time_Start"].to_numpy(), np.arange(92200, 92999))
    matched = df.drop_nulls(["C6H10O5", "C6H10O5_right"])
    print(
        "EESI overlap and max absolute discrepancy",
        matched.height,
        (matched["C6H10O5"] - matched["C6H10O5_right"]).abs().max(),
    )
    assert (
        matched.height > 600
        and (matched["C6H10O5"] - matched["C6H10O5_right"]).abs().max() < 0.001
    )
    warm = []
    for f in files[2:]:
        day = int(f.split("_")[2])
        full = icartt(root / f, COV + TARGETS, 0, 180000)
        small = clipped(full)
        assert measure(full, day) == measure(small, day)
        warm.append(small.with_columns(pl.lit(day).cast(pl.Int64).alias("day")))
        print(day, full.height, small.height)
    colors = sample_colors(root / "fig2-000.png")
    write_tables(
        target,
        {
            "mixtures": workbook(root / WORKBOOK),
            "replicate_pixels": replicate_pixels(root / "figs3-000.png"),
            "ramp_control": control_pixels(root / "ramp-002.png"),
            "oil_inputs": oil.oil_inputs(sheet_rows(root / WORKBOOK)),
            **isomers.measured(root / "isomers.xml"),
            **panel.extract(
                sheet_rows(root / WORKBOOK), workbook(root / WORKBOOK)
            ),
            "reference": PURE,
            # Carrico et al. Fig. 5b,c. Three DFir-Dry rows in print order.
            # Original page 7 at a long edge of 1500 pixels, unrotated.
            "flame": pl.DataFrame(
                [
                    dict(
                        id=f"dry{j + 1}_{nm}",
                        diameter_nm=nm,
                        x=x,
                        y=y,
                        zero_y=origin,
                    )
                    for nm, origin, ys in [
                        (100, 931.17, [920.0, 913.5, 920.0]),
                        (250, 512.83, [507.5, 500.5, 507.0]),
                    ]
                    for j, (x, y) in enumerate(
                        zip([667.0, 718.0, 729.0], ys, strict=True)
                    )
                ]
            ),
            "sheridan": df.drop("C6H10O5_right"),
            "warm": pl.concat(warm),
            **summarize(sheet_rows(root / WORKBOOK)),
            "maxima": visible_maxima(root / "figs4-000.png"),
            "colors": colors,
            "host": descriptor(sheet_rows(root / WORKBOOK)),
            "fig2a": CENTERS,
            "fig2b": EDGE,
            "sheridan_image": FIG3,
            "berkeley": OBS,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("downloads", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.downloads, args.output)
