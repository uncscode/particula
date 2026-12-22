"""Extract compact reference inputs for the forward and interference tests."""

import argparse
import csv
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image


def jumps(source, out):
    """Independent-atom attenuation jumps from CXRO tabulations."""
    e = np.array([278, 320, 524, 526, 528, 548, 550])
    rows = []
    for element in "cohks":
        a, _, b = np.loadtxt(source / f"{element}.nff", skiprows=1).T
        f = np.interp(e, a, b)
        x = 2 * 2.8179403262e-15 * 1239.841984e-9 / e * f
        rows.append(
            dict(
                element=element,
                carbon_m2=x[1] - x[0],
                oxygen_m2=x[5:].mean() - x[2:5].mean(),
            )
        )
    pl.DataFrame(rows).write_csv(out / "cross_sections.csv")


def trace(source, out):
    """Digitize the blue curves in Cheng Fig. 2a,b, 1–2 px uncertainty."""
    image = np.asarray(Image.open(source / "cheng-2.png"))[:, :, :3].astype(int)
    if image.shape != (1487, 1750, 3):
        raise ValueError("Unexpected figure dimensions")
    r, g, b = image.transpose(2, 0, 1)
    blue = (b - r > 70) & (g > 80) & (b - g > 25)

    def axis(start, end):
        mask = blue[start:end, 80:727]
        keep = mask.any(0)
        y = start + np.nanmedian(
            np.where(mask[:, keep], np.arange(end - start)[:, None], np.nan),
            axis=0,
        )
        x = 300 + (np.where(keep)[0] + 80 - 79.5) * 700 / 648
        return np.interp(w, x, y)

    w = np.arange(310, 991, 5)
    n = 2 - (axis(410, 465) - 226.5) * 0.6 / 236.5
    k = (841.5 - axis(770, 820)) * 0.3 / 232.5
    pl.DataFrame(dict(wave=w, n=n, k=k)).write_csv(out / "eels.csv")


def mobility(raw, out):
    """Keep each scan for checking the effect of number normalization."""
    with (raw / "0906RBB_2.txt").open(encoding="latin1") as f:
        lines = list(csv.reader(f, delimiter="\t"))
    meta = {r[0]: r[1:] for r in lines if r}
    if (
        meta["Channels/Decade"] != ["64"]
        or meta["Weight"] != ["Number"]
        or meta["Title"] != ["BB PD Ambient"] * 30
        or meta["Status Flag"] != ["Normal Scan"] * 30
    ):
        raise ValueError("Unexpected mobility file")
    data = np.array(
        [r for r in lines if r and re.fullmatch(r"\s*\d+\.\d+", r[0])], float
    )
    n = data[:, 1:] / 64
    totals = next(
        v for k, v in meta.items() if k.startswith("Total Concentration")
    )
    np.testing.assert_allclose(n.sum(0), np.array(totals, float), rtol=1e-4)
    if np.any(n < 0):
        raise ValueError("Negative bin")
    pl.DataFrame(
        {"d_nm": data[:, 0], **{f"scan{i + 1}": x for i, x in enumerate(n.T)}}
    ).write_csv(out / "mobility.csv")


def hist(b, k="SAIonBCdiam_hist", x="SAIonBCdiam_hist_xaxis"):
    """Keep the plotted points only, excluding fit curves."""
    dat = []
    for r in csv.DictReader(io.StringIO(b.decode("utf-8-sig"))):
        try:
            xx, yy = float(r[x]), float(r[k])
        except (TypeError, ValueError):
            continue
        if np.isfinite(xx + yy):
            dat.append((xx, yy))
    return np.array(dat).T


def histograms(source):
    """Use the Figure 6 lab soot and S11c,e char controls, disjoint series."""
    yield (
        "soot",
        0,
        0,
        hist(
            (source / "nano-fig6.csv").read_bytes(),
            "SAIonBCdiam_hist_labSoot",
            "SAIonBCdiam_hist_xaxis_labSoot",
        ),
    )
    with zipfile.ZipFile(source / "Figure%20S11.zip") as z:
        for f in z.namelist():
            q = re.search(r"Fig_S11([ce])_x(\d+)_(\d+)mA_(\d+)C\.csv", f)
            if q:
                yield q[1] + q[2], int(q[3]), int(q[4]), hist(z.read(f))


def laboratory(source, out):
    """Extract detections and separate furnace-level optical series."""
    rows = []
    for key, p, t, (x, y) in histograms(source):
        if not len(x) or y.sum() <= 0 or np.any(y < 0):
            raise ValueError("Bad histogram")
        for u, v in zip(x, y, strict=True):
            rows.append(
                dict(sample=key, power_ma=p, temp_c=t, mscs=u, weight=v)
            )
    pl.DataFrame(rows).write_csv(out / "mscs.csv")
    frame = pl.read_csv(source / "nano-fig1.csv", infer_schema_length=None)
    # SP2 and optical panels have different row axes, align by temperature.
    a = frame.select("SP2_CS10.d", "SP2_f_rBC.d").drop_nulls()
    rho = pl.read_csv(source / "nano-s3.csv", infer_schema_length=None)
    # Compare the plotting columns line by line. Missing density at 250 C.
    n = len(frame["furnace.d"].drop_nulls())
    np.testing.assert_array_equal(
        frame["furnace.d"][:n], rho["furnace_forDensityFit.d"][:n]
    )
    audit = frame.head(n).select(
        "furnace.d",
        "MAC450_xAvg.d",
        "MAC870_xAvg.d",
        "f_450eBC_xAvg.d",
        "f_870eBC_xAvg.d",
        "SSA450nm_xAvg.d",
        "SSA870nm_xAvg.d",
    )
    audit.with_columns(rho["density_forFit.d"][:n]).write_csv(
        out / "temperature.csv"
    )
    a.write_csv(out / "sp2_fraction.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "raw", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    jumps(args.source, args.out)
    trace(args.source, args.out)
    mobility(args.raw, args.out)
    laboratory(args.source, args.out)
