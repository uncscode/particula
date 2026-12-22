"""Read the original plot strokes from the Sharpe supplements with Poppler.

Optional reproducibility step. The extracted numerical traces ship with the
study. The PDF and panel images do not. Visual reading order, material
crosswalk and axis locations were recorded manually.
"""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

# Text order in the PDF differs from reading order. Embedded RGB image
# numbers are followed by soft masks in the imaging supplement.
FILES = [
    4,
    10,
    2,
    6,
    0,
    8,
    16,
    22,
    14,
    20,
    12,
    18,
    28,
    34,
    26,
    32,
    24,
    30,
    40,
    46,
    38,
    44,
    36,
    42,
    52,
    58,
    50,
    56,
    48,
    54,
    64,
    70,
    62,
    68,
    60,
    66,
    72,
]
ids = """
SL-1 SL-2 SL-3 SL-4 SL-5 SF-1 BL-1 SL-6 SL-7 S&BL-1 S&BL-2 S&BL-3 BF-1 BL-2
BL-3 BL-4 BF-2 TB-1 BF-3 BF-4 BL-5 BL-6 BL-7 TB-2 BP-1 BL-8 BL-9 TB-3 BL-10
BL-11 BP-2 TB-4 TB-5 TB-6 TB-7 TB-8 TB-9
""".split()
to_table = {
    11: "S&BL-3",
    12: "S&BL-2",
    32: "TB-5",
    33: "TB-8",
    34: "TB-9",
    35: "TB-6",
    36: "TB-7",
    37: "TB-4",
}
names = """
heated-graphite ethylene HOPG micronized-graphite hexane ACE-ENA OSB-flame
methane diesel MDF-flame PLY-flame PES-flame festival-III pine sage
SYP-flame festival-VI Cheng-S5-black festival-X festival-VII DFU-flame peat
grass Mathai-3-black PO3 OSB-pyrolysis DFU-pyrolysis Mathai-3-red
SYP-pyrolysis MDF-pyrolysis PO1 Ijaz-6 Cheng-2c Cheng-S5-blue Ijaz-S4-green
Ijaz-S4-red Tivanski-8
""".split()
items = [
    ("ASOP", 25, 0.64),
    ("ASOP", 350, 0.53),
    ("SRFA", 25, 0.19),
    ("SRFA", 150, 0.25),
    ("SRFA", 350, 0.40),
    ("tar", 250, 0.41),
    ("tar", 300, 0.45),
    ("tar", 350, 0.44),
    ("tar", 400, 0.42),
    ("SOA", 25, 0.26),
    ("SOA", 150, 0.41),
    ("SOA", 350, 0.52),
    ("X1", 25, 0.09),
    ("X1", 389, 0.44),
    ("X2", 25, 0.08),
    ("X2", 389, 0.45),
    ("X4", 25, 0.24),
    ("X4", 389, 0.56),
    ("X5", 25, 0.28),
    ("X5", 389, 0.58),
]


def read_strokes(rgb, height, style):
    """Median height for the fit, upper edge for filled components."""

    def color(c):
        return np.all(rgb == c, axis=-1)

    def trace(mask):
        ok = mask.any(0)
        j = np.arange(mask.shape[1])
        return np.interp(
            j,
            j[ok],
            np.nanmedian(
                np.where(mask[:, ok], height[:, None], np.nan), axis=0
            ),
            left=0,
        )

    def envelope(mask):
        return np.max(np.where(mask, height[:, None], 0), axis=0)

    blue = color([26, 111, 223])
    green = color([55, 173, 107])
    gold = color([204, 153, 0])
    red = color([192, 14, 14])
    if style == "imaging":
        gold |= color([41, 31, 0])
        red |= color([19, 0, 0]) | color([177, 159, 159])
    else:
        gold |= color([245, 235, 204])
        red |= color([249, 231, 231])
    return (
        trace(green),
        trace(green | blue),
        envelope(gold),
        envelope(red),
        np.where(blue.any(0), trace(blue), np.nan)
        if blue.any()
        else np.full(blue.shape[1], np.nan),
    )


def imaging(src):
    """Locate the horizontal ticks independently on all 37 panels."""
    for i, num in enumerate(FILES, 1):
        rgb = np.array(Image.open(src / f"panel-{num:03}.png"))
        mask = np.array(Image.open(src / f"panel-{num + 1:03}.png"))
        y0 = np.where((mask[:, :278] > 0).sum(1) > 200)[0][-1]
        ticks = np.where((mask[y0 + 1, :278] > 0) & (np.arange(278) > 30))[0]
        if len(ticks) != 22:
            raise ValueError("Tick count changed")
        slope, offset = np.polyfit(np.arange(0, 43, 2), ticks, 1)
        x = np.arange(ticks[0] + 1, ticks[-1])
        label = (
            "SC"
            if i <= 9
            else "mixed"
            if i <= 12
            else "BC"
            if i == 37
            else "BrC"
        )
        meta = dict(
            panel=i,
            figure=f"S{i}",
            page=9 + (i - 1) // 6,
            image=num,
            material=names[i - 1],
            caption_id=ids[i - 1],
            table_id=to_table.get(i, ids[i - 1]),
            group="graphite" if i == 3 else label,
            x278=offset,
            x320=offset + 42 * slope,
            y0=y0,
            unit=(y0 - 13) / 1.1,
        )
        yield (
            meta,
            x,
            read_strokes(rgb[:, x], y0 - np.arange(len(mask)), "imaging"),
        )


def thermal(src):
    """Use the two observed frame sizes for the 20 heating spectra."""
    n = 0
    for j, total in enumerate([2, 3, 4, 3, 4, 4]):
        rgb = np.array(Image.open(src / f"heating-{j:03}.png"))[:, :, :3]
        for k in range(total):
            name, temp, sp = items[n]
            n += 1
            x0, x1 = (
                [(68, 545), (750, 1228)][k]
                if j == 0
                else [(68, 550), (757, 1239)][k % 2]
            )
            y0 = 459 if j == 0 else [463, 961][k // 2]
            ymax = 26 if k < 2 else 524
            x = np.arange(x0 + 2, x1 - 1)
            y = np.arange(ymax + 2, y0 + 1)
            meta = dict(
                panel=n + 37,
                figure=f"S{j + 6}" + chr(k + 65),
                page=j + 10,
                image=j,
                material=name,
                group="heat",
                temp_c=temp,
                sp2=sp,
                x278=x0,
                x320=x1,
                y0=y0,
                unit=(y0 - ymax) / 1.1,
            )
            yield meta, x, read_strokes(rgb[y, :][:, x], y0 - y, "heat")


def digitize(sources, out):
    """Verify original inputs and emit the compact digitization tables."""
    out.mkdir(parents=True, exist_ok=True)
    panels = []
    raw = []
    with tempfile.TemporaryDirectory() as tmp:
        for filename, digest, flags, target in [
            (
                "si.pdf",
                "0dcbc077f2e2a2dc8a0298c550075bbd9a2b1bdcb3a78bae54878d14f1e6165f",
                [],
                "panel",
            ),
            (
                "graph.pdf",
                "818ed126282d528722f6a893b014d2e427fce2675bb1913fdb5f483c529d048b",
                ["-f", "10", "-l", "15"],
                "heating",
            ),
        ]:
            path = sources / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected source {path}")
            subprocess.run(  # noqa: S603 (local pdfimages, fixed flags)
                [
                    shutil.which("pdfimages") or "pdfimages",
                    *flags,
                    "-png",
                    path,
                    Path(tmp) / target,
                ],
                check=True,
            )
        for reader in (imaging, thermal):
            for m, x, curves in reader(Path(tmp)):
                panels.append(m)
                raw.extend(
                    (m["panel"], *row) for row in zip(x, *curves, strict=True)
                )
    pl.DataFrame(panels, infer_schema_length=None).write_csv(out / "panels.csv")
    pl.DataFrame(
        raw,
        schema=[
            "panel",
            "x",
            "fit",
            "with_dots",
            "aromatic",
            "graphitic",
            "blue",
        ],
        orient="row",
    ).write_csv(out / "traces.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    digitize(args.sources, args.out)
