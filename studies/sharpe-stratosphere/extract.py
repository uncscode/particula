"""Check digitized size bars, positions, masks and spectra against three locally supplied PDFs.

Uses the Poppler command pdfimages on the exact files listed in data.md.
No source images are retained. This optional check is separate from the
offline replay, which uses the compact pixel measurements directly.
"""

import argparse
import csv
import subprocess
import tempfile
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from verify import DATA

# Native image numbers within pages 9–15, reading rows from left to right.
# Each RGB image has a separate transparency mask at the following index.
ORDER = [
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
LABELS = (
    "SL-1 SL-2 SL-3 SL-4 SL-5 SF-1 BL-1 SL-6 SL-7 S&BL-1 S&BL-2 S&BL-3 "
    "BF-1 BL-2 BL-3 BL-4 BF-2 TB-1 BF-3 BF-4 BL-5 BL-6 BL-7 TB-2 "
    "BP-1 BL-8 BL-9 TB-3 BL-10 BL-11 BP-2 TB-4 TB-5 TB-6 TB-7 TB-8 TB-9"
).split()


def raster(pdf, start, stop, prefix):
    subprocess.run(
        [
            "pdfimages",
            "-f",
            str(start),
            "-l",
            str(stop),
            "-png",
            str(pdf),
            str(prefix),
        ],
        check=True,
    )

    def read(index, mode="RGB"):
        with Image.open(f"{prefix}-{index:03}.png") as image:
            return np.array(image.convert(mode))

    return read


def optical_trace(image, x, lower, upper):
    """Median ordinate of the gray line across three neighboring columns."""
    start = round(upper) + 4
    readings = []
    for col in range(x - 1, x + 2):
        line = image[start : round(lower) - 2, col]
        gray = (np.ptp(line, axis=1) < 20) & (abs(line.mean(axis=1) - 77) < 28)
        y = np.flatnonzero(gray)
        if y.size:
            readings.append(start + np.median(y))
    if not readings:
        raise ValueError(f"Missing gray line near x={x}")
    return round(float(np.median(readings)), 2)


def size_rows(image):
    """Read Figure 3A and 3C given the manually located frame limits."""
    yield "flight j x xi occupied height_px ec_px gray_y".split()
    with ZipFile(DATA / "digitizations.zip") as archive:
        axes = list(csv.reader(StringIO(archive.read("frame.csv").decode())))
    for row in axes[1:]:
        flight = int(row[0])
        left, right, lower, upper, x0, x1, y0, y1 = map(float, row[1:])
        for j in range(-22, 0):
            x = round(left + (j + 16.5) * (right - left) / 16)
            xi = round(x1 + (j + 0.5) * (x1 - x0) / (16 * np.log10(25)))
            # The leftmost bars are shaded and have lower contrast.
            bottom = round(lower)
            crop = image[bottom - 115 : bottom, x - 5 : x + 6]
            colored = np.ptp(crop, axis=2) > (18 if j < -16 else 80)
            distance = lower - bottom + 115.5 - np.arange(115)[:, None]
            heights = np.where(colored, distance, 0)
            if j < -16:
                heights[heights > 70] = 0  # lettering above the shaded bars
            height = float(np.median(np.max(heights, axis=0)))
            start = int(np.ceil(y0 + 1))
            rgb = np.median(
                image[start : int(np.floor(y1)), xi - 1 : xi + 2], axis=1
            )
            occupied = int(
                np.count_nonzero(np.ptp(rgb, axis=1) > 10) > len(rgb) / 2
            )
            purple = np.flatnonzero(
                np.minimum(rgb[:, 0], rgb[:, 2]) > rgb[:, 1] + 50
            )
            ec = (
                round(y1 - (start + int(purple[0]) - 0.5), 3)
                if len(purple)
                else 0
            )
            gray = None
            if -13 <= j <= -6:
                top = upper if j < -8 else lower - (lower - upper) * 0.34
                gray = optical_trace(image, x, lower, top)
            yield [flight, j, x, xi, occupied, height, ec, gray]


def class_rows(image, bars):
    """Classify Figure 3 inset colors, including the shaded left end."""
    yield "flight j oc_px ocin_px in_px ocec_px ocecin_px".split()
    colors = np.array(
        [
            [0, 170, 0],
            [79, 189, 255],
            [26, 111, 223],
            [221, 0, 220],
            [160, 0, 200],
        ]
    )
    with ZipFile(DATA / "digitizations.zip") as archive:
        limits = {
            int(r["flight"]): (
                int(np.ceil(float(r["inset_top"]) + 1)),
                int(np.floor(float(r["inset_bottom"]))),
            )
            for r in csv.DictReader(
                StringIO(archive.read("frame.csv").decode())
            )
        }
    for flight, j, _, x, occupied, *_rest in bars:
        start, stop = limits[flight]
        rgb = np.median(image[start:stop, x - 1 : x + 2], axis=1)
        palette = colors if j >= -16 else colors * 0.2 + 255 * 0.8
        visible = rgb[np.ptp(rgb, axis=1) > 10]
        selected = np.argmin(
            ((visible[:, None] - palette) ** 2).sum(axis=2), axis=1
        )
        yield [flight, j, *(np.bincount(selected, minlength=5) * occupied)]


def fraction_rows(image, bars):
    """Fit the six ordered color blocks of the Figure 4A insets."""
    yield "flight j x y width b0 b1 b2 b3 b4 b5".split()
    colors = np.array(
        [
            [79, 189, 255],
            [145, 255, 145],
            [0, 222, 0],
            [0, 188, 0],
            [0, 146, 0],
            [0, 95, 0],
        ]
    )
    limits = {
        15: (554.3, 23.7),
        17: (1129.4, 23.7),
        18: (554, 427.1),
        19: (1129.5, 427.1),
        21: (555.4, 838.5),
        23: (1129.3, 838.5),
    }
    for flight, j, _, _xi, occupied, *_rest in bars:
        if not occupied or flight not in limits:
            continue
        right, top = limits[flight]
        x = round(right + (j + 0.5) * 133 / (16 * np.log10(25)))
        y = round(top + 2)
        rgb = np.median(image[y : y + 135, x - 1 : x + 2], axis=1)
        palette = colors if j >= -16 else colors * 0.2 + 255 * 0.8
        # Least squared color error with a monotone path through the palette.
        error = ((rgb[::-1, None] - palette) ** 2).sum(axis=2)
        costs = np.vstack([np.zeros(6), error.cumsum(axis=0)])
        best = costs[:, 0]
        parents = []
        for col in range(1, 6):
            diff = best - costs[:, col]
            record = diff == np.minimum.accumulate(diff)
            parents.append(
                np.maximum.accumulate(np.where(record, np.arange(len(diff)), 0))
            )
            best = costs[:, col] + np.minimum.accumulate(diff)
        edges = [135]
        for parent in reversed(parents):
            edges.append(parent[edges[-1]])
        yield [flight, j, x, y, 135, *np.diff([0, *reversed(edges)])]


def composition_rows(points, stacks):
    """Read Figure 7 marker centers and separate EC color runs in Figure S7."""
    seeds = [
        (15, 397, 440),
        (17, 300, 546),
        (18, 327, 558),
        (19, 314, 578),
        (21, 397, 521),
        (23, 294, 516),
    ]
    edges = [139, 318, 730, 834, 1092, 1189, 1352]
    diversity = [
        "flight x y xlo xhi ylo yhi left right green_px total_px".split()
    ]
    stripes = ["flight x_left x_right x oc_px ec_px in_px".split()]
    palette = [[0, 170, 0], [221, 0, 220], [79, 189, 255]]
    for (flight, x, y), lo, hi in zip(
        seeds, edges[:-1], edges[1:], strict=True
    ):
        yy, xx = np.where(np.all(points == points[y, x], axis=2))
        around = (abs(xx - x) < 24) & (abs(yy - y) < 24)
        xx, yy = xx[around], yy[around]
        region = stacks[17:330, lo:hi]
        green = np.all(region == palette[0], axis=2)
        diversity.append(
            [
                flight,
                round(xx.mean(), 2),
                round(yy.mean(), 2),
                xx.min(),
                xx.max(),
                yy.min(),
                yy.max(),
                lo,
                hi,
                green.sum(),
                green.size,
            ]
        )
        count = np.all(region == palette[1], axis=2).sum(axis=0)
        visible = np.flatnonzero(count)
        for run in np.split(visible, np.flatnonzero(np.diff(visible) > 1) + 1):
            if not len(run):
                continue
            column = run[count[run].argmax()]
            values = [
                np.all(region[:, column] == rgb, axis=1).sum()
                for rgb in palette
            ]
            stripes.append(
                [flight, lo + run[0], lo + run[-1], lo + column, *values]
            )
    return diversity, stripes


def position_rows(image):
    """Recover Figure 6 marks from row widths and verify each color."""
    yield "radial_bin x y od_bin rgb_error".split()
    palette = np.array(
        [
            np.median(image[round(589 - 369 * (j + 0.5) / 10), 884:925], axis=0)
            for j in range(10)
        ]
    )
    for j in range(10):
        y = round(693 - 652 * (j + 0.5) / 10)
        colored = np.ptp(image[y - 3 : y + 4, 230:800], axis=2) > 15
        active = np.flatnonzero(np.any(colored, axis=0))
        if not active.size:
            continue
        n = round((active[-1] - active[0] + 1) / 16.63)
        for x in np.rint(488 + (np.arange(n) - (n - 1) / 2) * 16.63).astype(
            int
        ):
            color = np.median(image[y - 3 : y + 4, x - 3 : x + 4], axis=(0, 1))
            delta = np.linalg.norm(color - palette, axis=1)
            assert delta.min() < 12 < np.partition(delta, 1)[1]
            yield [j, x, y, int(delta.argmin()), round(float(delta.min()), 2)]


def masks(panel, image, threshold, scale, bounds):
    """Component geometry in the rendered image, before and after erosion."""
    x0, x1, y0, y1 = bounds
    crop = image[y0:y1, x0:x1].astype(int)
    lab, _ = ndi.label(np.ptp(crop, axis=2) > threshold, np.ones((3, 3)))
    for j, sl in enumerate(ndi.find_objects(lab)):
        mask = ndi.binary_fill_holes(lab[sl] == j + 1)
        points = np.array(np.where(mask)).T
        n = len(points)
        area = n / scale**2
        sed = np.cbrt(0.1**3 + 3 * 0.1 * area / np.pi) * 1000
        if sed < 1000 * 10 ** (-0.5):
            continue
        dist = np.linalg.norm(points - np.mean(points, axis=0), axis=1)
        inner = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1][mask]
        xx = sl[1].start + x0
        yy = sl[0].start + y0
        for exclude in [0.0, 0.0175, 0.035, 0.070]:
            active = inner > exclude * scale
            assert np.any(active)
            norm = dist[active] / np.max(dist)
            tails = [np.mean(norm >= t / 10) for t in range(1, 10)]
            yield [
                panel,
                threshold,
                xx,
                yy,
                round(sed, 3),
                n,
                round(exclude * 1000, 2),
                active.sum(),
                np.mean(norm),
                *tails,
            ]


def mask_rows(paper, supplement):
    yield "panel threshold x y sed_nm size edge_nm usable mean t1 t2 t3 t4 t5 t6 t7 t8 t9".split()
    for threshold in [48, 80, 112]:
        yield from masks("3B", paper, threshold, 30, (1284, 2024, 18, 574))
        yield from masks(
            "S4B", supplement, threshold, 130 / 2.2, (715, 1210, 0, 725)
        )


def trace(mask, lo, hi, first, last):
    x = np.array([j for j in range(lo, hi) if mask[:, j].any()])
    y = np.array([np.median(np.flatnonzero(mask[:, j])) for j in x])

    def value(ev, shift=0):
        return round(
            np.interp(first + (last - first) * (ev - 278) / 42 + shift, x, y), 6
        )

    return x, y, value


def flight_rows(read):
    """Figure S5B, line colours taken from the legend."""
    yield "flight start end pre post inner_pre inner_post left peak right cooh y301 y307 y315".split()
    image, alpha = read(0), read(1, "L")
    colors = {
        15: (255, 127, 127),
        17: (255, 211, 127),
        18: (163, 255, 115),
        19: (115, 223, 255),
        21: (115, 178, 255),
        23: (223, 115, 255),
    }
    for flight, color in colors.items():
        mask = np.all(image == color, axis=2) & (alpha > 64)
        mask[:290] = False
        x, y, value = trace(mask, 803, 1358, 801, 1358.5)
        yield [
            flight,
            x[0],
            x[-1],
            y[0],
            y[-1],
            value(278, 4),
            value(320, -4),
            *[value(285.4, i) for i in [-1, 0, 1]],
            *[value(ev) for ev in [288.5, 301, 307, 315]],
        ]


def reference_rows(read):
    """Use the fitted green curve in each published reference panel."""
    yield "panel label group split x0 x1 start end y0 pre post inner_pre inner_post left peak right y301 y307 y315".split()
    for i, (k, label) in enumerate(zip(ORDER, LABELS, strict=True), 1):
        image = read(k)
        alpha = read(k + 1, "L")
        mask = np.all(image == [55, 173, 107], axis=2)
        dark = np.all(image < 35, axis=2) & (alpha > 90)
        lo, hi = np.flatnonzero(dark.sum(axis=0) > 150)
        x, y, value = trace(mask, lo + 1, hi, lo, hi)
        assert len(y) > 200 and hi - x[-1] <= 2
        zero = np.flatnonzero(alpha[:, lo] > 90)[-1] - 2
        group = (
            "anchor"
            if i == 3
            else "SC"
            if i <= 9
            else "mixed"
            if i <= 12
            else "ambiguous"
            if i == 37
            else "BrC"
        )
        split = "pilot" if i <= 6 or 25 <= i <= 30 else "held"
        yield [
            i,
            label,
            group,
            split,
            lo,
            hi,
            x[0],
            x[-1],
            zero,
            y[0],
            y[-1],
            value(278, 2),
            value(320, -2),
            *[value(285.4, dx) for dx in [-1, 0, 1]],
            *[value(ev) for ev in [301, 307, 315]],
        ]


def check(key, rows):
    out = StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    with ZipFile(DATA / "digitizations.zip") as archive:
        assert archive.read(key + ".csv") == out.getvalue().encode(), key
    print("Exact match", key, len(out.getvalue().splitlines()) - 1, "records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["paper", "supplement", "reference"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paper = raster(args.paper, 8, 10, root / "a")
        bars = list(size_rows(paper(0)))
        check("bars", bars)
        check("classes", class_rows(paper(0), bars[1:]))
        check("ovf2", fraction_rows(paper(2), bars[1:]))
        diversity, stripes = composition_rows(
            raster(args.paper, 11, 11, root / "e")(0),
            raster(args.supplement, 14, 14, root / "f")(0),
        )
        check("diversity", diversity)
        check("stripes", stripes)
        check("marks", position_rows(paper(5)))
        after = raster(args.supplement, 8, 8, root / "b")
        check("masks", mask_rows(paper(0), after(0)))
        check("s5", flight_rows(raster(args.supplement, 11, 11, root / "c")))
        check(
            "spectra", reference_rows(raster(args.reference, 9, 15, root / "d"))
        )


if __name__ == "__main__":
    main()
