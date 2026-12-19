"""Rebuild compact inputs from the Sharpe supplement and Morales archive."""

import argparse
import shutil
import subprocess
import xml.etree.ElementTree as ET
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import polars as pl
from controls import check_fields
from PIL import Image
from scans import reduce_scans
from shrinkage import montage, segments
from standards import STAGE_C, standard_fields
from tables import write

SAMPLES = ("X1", "X2", "X4", "X5")
# Table S2 (pp. 5–6), in the authors' sample and temperature order.
INDICES = {
    "ASOP": [(25, 0.64), (350, 0.53)],
    "SRFA": [(25, 0.19), (150, 0.25), (350, 0.40)],
    "Tar ball": [(250, 0.41), (300, 0.45), (350, 0.44), (400, 0.42)],
    "Toluene SOA": [(25, 0.26), (150, 0.41), (350, 0.52)],
    "X1": [(25, 0.09), (389, 0.44)],
    "X2": [(25, 0.08), (389, 0.45)],
    "X4": [(25, 0.24), (389, 0.56)],
    "X5": [(25, 0.28), (389, 0.58)],
    "HOPG": [(25, 1.0)],
}


def markers(folder):
    """Read outer limits of overlapping rings. Never allocate hidden tracks."""
    rows = []
    for i, sample in enumerate(SAMPLES):
        mask = np.asarray(Image.open(folder / f"panel-{2 * i + 1:03}.png"))
        zero = (511.0, 504.5, 681.5, 504.5)[i]
        one = (347.0, 341.0, 518.0, 341.0)[i]
        columns = (
            [111, 154, 241, 415, 546, 612, 678, 744]
            if i == 0
            else [110, 154, 240, 414, 544, 610, 676, 742]
        )
        for temp, x in zip(
            [25, 50, 100, 200, 275, 313, 351, 389], columns, strict=True
        ):
            start = int(one) - 12
            ys = (
                np.where(mask[start : start + 128, x - 1 : x + 2] > 128)[0]
                + start
            )
            top, bottom = int(ys.min() + 6), int(ys.max() - 6)
            lo, hi = (zero - bottom) / (zero - one), (zero - top) / (zero - one)
            if temp == 25:
                assert max(abs(lo - 1), abs(hi - 1)) < 0.01
                lo = hi = 1.0
            assert 0 < lo <= hi <= 1.02
            rows.append(
                (
                    sample,
                    ("B1", "L9", "L6", "L2")[i],
                    f"S{i + 2}",
                    temp,
                    x,
                    zero,
                    one,
                    top,
                    bottom,
                    lo,
                    hi,
                )
            )
    return pl.DataFrame(
        rows,
        schema="sample grid figure temp_c x y0 y1 top bottom dmin dmax".split(),
        orient="row",
    )


def spectra(folder):
    """Calibrate the blue X-ray trace and the authors' red fitted component."""
    rows = []
    peaks = []
    for i, sample in enumerate(SAMPLES):
        image = np.asarray(
            Image.open(folder / f"panel-{12 + i // 2:03}.png")
        ).astype(int)
        for j, temp in enumerate([25, 389]):
            key = (sample, f"S{10 + i // 2}", "ABCD"[(i % 2) * 2 + j], temp)
            left, right = [(91.0, 550.0), (780.0, 1238.5)][j]  # 280 and 320 eV
            zero, one = [(462.5, 65.5), (960.5, 564.0)][i % 2]
            x0, y0 = int(left) - 12, int(zero) - 420
            area = image[y0 : int(zero) + 2, x0 : int(right)]
            blue = (area == [26, 111, 223]).all(axis=2)
            if sample == "X5":
                # Fig. S11C,D also uses this blue for the carbonate fit.
                # Mask that isolated lower curve, leaving the raw trace.
                y_local, x_local = np.where(blue)
                ev = 280 + (x_local + x0 - left) * 40 / (right - left)
                od = (zero - y_local - y0) / (zero - one)
                fitted = (ev > 289) & (ev < 292) & (od < 0.45)
                blue[y_local[fitted], x_local[fitted]] = False
            for x in np.flatnonzero(blue.any(0)):
                y = float(np.median(np.flatnonzero(blue[:, x]))) + y0
                energy = 280 + (x + x0 - left) * 40 / (right - left)
                if 283.5 <= energy:
                    rows.append(
                        (
                            *key,
                            int(x + x0),
                            y,
                            energy,
                            (zero - y) / (zero - one),
                        )
                    )
            r, g, b = area.transpose(2, 0, 1)
            yr, xr = np.where((r - g > 80) & (r - b > 80))
            energy = 280 + (xr + x0 - left) * 40 / (right - left)
            ypeak = int(yr[(energy >= 304) & (energy <= 310)].min() + y0)
            peaks.append(
                (
                    *key,
                    left,
                    right,
                    zero,
                    one,
                    ypeak,
                    (zero - ypeak) / (zero - one),
                )
            )
    keys = "sample figure panel temp_c "
    return {
        "trace": pl.DataFrame(
            rows, schema=(keys + "x y energy_ev norm_od").split(), orient="row"
        ),
        "fit": pl.DataFrame(
            peaks,
            schema=(keys + "x280 x320 y0 y1 peak_y peak_od").split(),
            orient="row",
        ),
    }


def smps(raw):
    """Read the populated bins in the original dry-aerosol spreadsheet."""
    with ZipFile(BytesIO(raw)) as book:
        # Both inputs come from the exact workbook pinned in extract().
        root = ET.fromstring(  # noqa: S314
            book.read("xl/worksheets/sheet1.xml")
        )
        strings = [
            "".join(node.itertext())
            for node in ET.fromstring(book.read("xl/sharedStrings.xml"))  # noqa: S314
        ]
    rows = root.findall(".//{*}row")
    labels = [strings[int(node.text)] for node in rows[1].findall("{*}c/{*}v")]
    assert tuple(labels[1:]) == SAMPLES * 2
    values = []
    for row in rows[2:]:
        cells = {
            c.attrib["r"][0]: float(c.findtext("{*}v"))
            for c in row.findall("{*}c")
            if c.find("{*}v") is not None
        }
        if not cells.keys() - {"A"}:
            continue
        assert set(cells) == set("ABCDEFGHI")
        for sample, n, m in zip(SAMPLES, "BCDE", "FGHI", strict=True):
            values.append(
                (
                    sample,
                    int(row.attrib["r"]),
                    cells["A"] * 1000,
                    cells[n],
                    cells[m],
                )
            )
    assert len(values) == 400
    return pl.DataFrame(
        values,
        schema="sample source_row d_nm dn_dlog10_per_l dm_dlog10_mg_l".split(),
        orient="row",
    )


def checked(raw, digest):
    """Validate bytes against a pinned digest before parsing."""
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Source hash mismatch")
    return raw


def extract(pdf, archive, standards):
    """Rebuild chart data and signal summaries from three source files."""
    checked(
        pdf.read_bytes(),
        "818ed126282d528722f6a893b014d2e427fce2675bb1913fdb5f483c529d048b",
    )
    tables = {
        "sp2": pl.DataFrame(
            [(k, t, v) for k, items in INDICES.items() for t, v in items],
            schema=["sample", "temp_c", "normalized_sp2"],
            orient="row",
        )
    }
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        binary = shutil.which("pdfimages")
        if binary is None:
            raise RuntimeError(
                "Install Poppler pdfimages for source extraction."
            )
        # Pinned supplement, absolute paths, no shell.
        subprocess.run(  # noqa: S603
            [binary, "-all", str(pdf.resolve()), str(folder / "panel")],
            check=True,
        )
        tables.update(spectra(folder))
        tables["tem"] = markers(folder)
        tables["montage"] = montage(folder)
        tables["segments"] = segments(folder, tables["tem"])
    with (
        ZipFile(archive) as outer,
        ZipFile(BytesIO(outer.read("10_4231_XR71-ZM27/bundle.zip"))) as bundle,
    ):
        with ZipFile(
            BytesIO(bundle.read("Particle Concentrations.zip"))
        ) as psd:
            tables["smps"] = smps(
                checked(
                    psd.read("Particle Concentrations/SMPS.xlsx"),
                    "8c60392ddd72ff80ca31a6e5c09e36cc8a84f4eaea70cee5ef36e87da666a26c",
                )
            )
        raw = checked(
            bundle.read("STXM.zip"),
            "a5af49dd8fa59c178b8cd681f3c2e1f2d1a5bdb28209b52cd97913b67ffc29cd",
        )
    with ZipFile(BytesIO(raw)) as source:
        tables.update(reduce_scans(source))
        tables.update(check_fields(source, tables["pairs"]))
    tables["standards"], digest = standard_fields(standards)
    if digest != STAGE_C:
        raise ValueError("Different set of standard frames")
    # Poulain et al. (2014), Appendix A, Table A1, p. 10156.
    tables["poulain"] = pl.DataFrame(
        dict(
            flow_l_min=[1, 3, 5, 10],
            minimum_s=[9.4, 3.1, 1.9, 0.9],
            mean=[1.03, 1.0, 1.0, 1.05],
            sd=[0.13, 0.09, 0.12, 0.08],
            median=[1.02, 0.99, 0.99, 1.06],
        )
    )
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("standards", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, extract(args.pdf, args.archive, args.standards))
