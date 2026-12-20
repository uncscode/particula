"""Rebuild the Helmos sample and parcel inputs from EnviDat 537 v1.0."""

import json
from difflib import SequenceMatcher
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import polars as pl
from openpyxl import load_workbook
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
OUT = Path(".artifacts/helmos-activation")
c = pl.col


def retrieve():
    """Check each workbook before reading its values with formulas cached."""
    sheets = {}
    for url, digest in json.loads((HERE / "sources.json").read_text()).items():
        name = Path(url).stem.removeprefix("figure_")
        if not url.startswith("https://www.envidat.ch/dataset/"):
            raise ValueError("Expected an EnviDat workbook")
        with urlopen(url, timeout=90) as response:  # noqa: S310
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Source changed: {url}")
        book = load_workbook(BytesIO(data), read_only=True, data_only=True)
        for sheet in book:
            if sheet.title == "Metadata":
                continue
            values = iter(sheet.values)
            if name in ("s3", "s4", "5_sd"):
                sheets[name + sheet.title] = list(values)
                continue
            if "4d" in name and sheet.title != "Interstitial":
                continue
            fields = list(next(values))[1:]
            rows = [
                (
                    row[0],
                    *(
                        float(v) if isinstance(v, (int, float)) else None
                        for v in row[1:]
                    ),
                )
                for row in values
                if row[0] is not None
            ]
            schema = [("time", pl.Datetime)] + [(k, pl.Float64) for k in fields]
            sheets[name] = pl.DataFrame(rows, schema=schema, orient="row").sort(
                "time"
            )
        book.close()
    return sheets


def align(sheets):
    """Match S4 to S3 by unique radii in ordered runs of at least three."""
    pairs = []
    for layer, col, expected in [("FTL", 0, 388), ("PBL", 4, 791)]:
        a = [r for r in sheets["s4" + layer][1:] if r[3] is not None]
        b = [r for r in sheets["s3Data"][2:] if r[col + 3] is not None]
        left = [str(r[3]) for r in a]
        right = [str(r[col + 3]) for r in b]
        blocks = SequenceMatcher(
            None, left, right, autojunk=False
        ).get_matching_blocks()
        start = len(pairs)
        for u, v, size in blocks:
            if size < 3:
                continue
            for j in range(size):
                if left.count(left[u + j]) == right.count(right[v + j]) == 1:
                    r = a[u + j]
                    pairs.append(
                        (r[0], layer, float(r[3]), float(b[v + j][col + 2]))
                    )
        if len(pairs) - start != expected:
            raise ValueError("Unexpected number of unique radii")
    probe = pl.DataFrame(
        pairs, schema=["time", "layer", "radius", "drops"], orient="row"
    ).sort("time")
    if probe["time"].n_unique() != len(probe):
        raise ValueError("Repeated probe timestamp")
    return probe


def select(sheets):
    """Pair the published model outputs before applying the hourly screens."""
    paired = (
        sheets["6"]
        .join(sheets["7"], on="time", validate="1:1", suffix="_7")
        .sort("time")
    )
    p = paired.drop_nulls().filter(
        pl.max_horizontal("Nd_cm3_PVM100", "Ndcm3_HAC", "Ndcm3_VL") <= 400
    )
    if (len(paired), len(paired.drop_nulls()), len(p)) != (163, 75, 65):
        raise ValueError("Unexpected paired sample")
    paired.write_csv(OUT / "pairs.csv")
    for site in ("VL", "HAC"):
        n = p["Nd_cm3_PVM100"] / p["Ndcm3_" + site]
        s = p["sx_HAC"] / p["Smax_" + site + "_7"]
        near = n.is_between(0.75, 1.25)
        match = s.is_between(0.75, 1.25)
        print(
            site,
            near.sum(),
            match.sum(),
            (near & match).sum(),
            "inverse",
            (
                (1 / n).is_between(0.75, 1.25) & (1 / s).is_between(0.75, 1.25)
            ).sum(),
        )
    hourly = (
        sheets["2"]
        .join(sheets["5_boxplot"], on="time", validate="1:1")
        .sort("time")
    )
    clean = p.filter(c("eBC_880") < 0.01)
    events = clean.join_asof(
        hourly.rename({"time": "hour"}),
        left_on="time",
        right_on="hour",
        strategy="nearest",
        tolerance="30m",
    ).filter((c("Tair_Avg") > 0) & (1.8 * c("Re_um") > 13.5))
    if (len(hourly), len(clean), len(events)) != (1181, 16, 12):
        raise ValueError("Unexpected hourly overlap")
    return events, hourly


def budget(i, r, fits):
    """Evaluate the averaged spectrum and the favorable restoration bound."""
    e, slope, sx = fits.select("E", "C", "sx").to_numpy().T

    def response(s):
        return np.mean(e / (1 + (s / sx) ** slope))

    d = r["Nd_cm3_PVM100"]
    peak = r["Smax_VL_7"]
    active = response(peak)
    plateau = e.mean()
    need = plateau - 2 * active
    scale = r["P"] / 1013.25 * 273.15 / (273.15 + r["Tair_Avg"])
    top = response(1.0)

    def midpoint(n):
        return brentq(lambda s: 2 * response(s) + n - plateau, 0.001, 3)

    return dict(
        i=i,
        time=r["time"],
        D=d,
        p=peak,
        plateau=plateau,
        count=active,
        need=need,
        short=need - d,
        median=midpoint(0),
        sMin=midpoint(d),
        factor=scale,
        standard=scale * need - d,
        top=top,
        capped=scale * (top - 2 * active) - d,
        raised=scale * (top - 2 * active) - 1.158 * d,
    )


def main():
    """Save the timed evidence, window averages and inputs to the parcel."""
    OUT.mkdir(exist_ok=True, parents=True)
    sheets = retrieve()
    events, hourly = select(sheets)
    probe = align(sheets)
    counter = pl.concat([sheets["4d_ftl"], sheets["4d_pbl"]]).sort("time")
    bins = [
        k for k in hourly.columns if k.startswith("D") and k.endswith("nm_HAC")
    ]
    diam = [float(k[1:-6].replace("_", ".")) for k in bins]
    shape = np.array([float(row[5] or 0) for row in sheets["5_sdData"][2:]])
    if not (len(diam) == len(shape) == 40 and shape.min() >= 0):
        raise ValueError("Invalid dry size distribution")
    spectra = {"nm": diam, "activated": shape / shape.sum()}
    inputs, bounds, records, fit_rows = [], [], [], []
    for i, r in enumerate(events.iter_rows(named=True)):

        def minutes(frame, start=r["time"]):
            return (frame["time"] - start).dt.total_seconds().to_numpy() / 60

        dt = minutes(probe)
        centered = probe.filter((dt >= -36) & (dt < 36))
        obs = probe.filter((dt >= 0) & (dt < 72))
        dt = minutes(counter)
        scans = counter.filter((dt >= 0) & (dt < 72))
        fits = scans.drop_nulls()
        records.append(obs.with_columns(i=pl.lit(i)))
        fit_rows.append(scans.with_columns(i=pl.lit(i)))
        d = r["Nd_cm3_PVM100"]
        if not (len(obs) == 12 and abs(obs["drops"].mean() - d) < 2e-06):
            raise ValueError("Forward probe average failed")
        strict = (
            len(fits) == 12
            and abs(fits["sx"].mean() - r["sx_HAC"]) < 1e-6
            and 2 * obs["radius"].min() > 13.5
        )
        match = 0.75 <= d / r["Ndcm3_VL"] <= 1.25
        if strict and match:
            bounds.append(budget(i, r, fits))
        dt = minutes(hourly)
        w = np.maximum(0, np.minimum(72, dt + 60) - np.maximum(0, dt)) / 72
        z = hourly.filter(w > 0)
        w = w[w > 0]
        if not np.isclose(w.sum(), 1):
            raise ValueError("Missing hourly coverage")
        avg = {
            k: float(w @ z[k].to_numpy())
            for k in (
                "P",
                "sw",
                "Tair_Avg",
                "Activation_Temperature",
                "Ntot_VL_amb",
                "Ntot_HAC_amb",
            )
        }
        # Bearing from the summit toward Vathia Lakka, clockwise from north.
        bearing = np.arctan2(
            (22.193391 - 22.196115) * np.cos(np.deg2rad(38)),
            37.999473 - 37.984076,
        )
        projection = (
            -np.cos(np.deg2rad(z["WD_Azim_Avg"].to_numpy()) - bearing)
            * z["WV_Azim_Avg"].to_numpy()
        )
        raw = w @ z.select(bins).to_numpy()
        if not (
            raw.min() > -0.02 and abs(raw.sum() - avg["Ntot_HAC_amb"]) < 1e-05
        ):
            raise ValueError("Invalid signed bin sum")
        spectra[f"event{i}"] = raw
        inputs.append(
            dict(
                i=i,
                time=r["time"],
                D=d,
                R=obs["radius"].mean(),
                sx=r["sx_HAC"],
                strict=strict,
                match=match,
                centered=centered["drops"].mean(),
                hour=r["hour"],
                hour_P=r["P"],
                hour_C=r["Tair_Avg"],
                hour_R=r["Re_um"],
                along=float(w @ projection),
                **avg,
            )
        )
    if not (len(bounds) == 6 and sum(a["strict"] for a in inputs) == 7):
        raise ValueError("Unexpected number of matched windows")
    for name, frame in [
        ("bounds", pl.DataFrame(bounds)),
        ("forcing", pl.DataFrame(inputs)),
        ("sizes", pl.DataFrame(spectra)),
        ("samples", pl.concat(records)),
        ("fits", pl.concat(fit_rows)),
    ]:
        frame.write_csv(OUT / f"{name}.csv")
    print(OUT)


if __name__ == "__main__":
    main()
