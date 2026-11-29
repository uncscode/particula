"""Re-read Yeom et al. Figures 1–2 from the open DOE manuscript.

Run with the downloaded author manuscript as the only positional argument.
See README.md for figure axes, plot conventions and error estimates.
"""

import argparse
import csv
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.integrate import trapezoid
from scipy.ndimage import find_objects, label
from scipy.signal import correlate

OUT = Path(__file__).resolve().parent
cases = {
    "clean-B": (0, 0, 255),
    "clean-E": (0, 255, 255),
    "polluted-B": (255, 0, 0),
    "polluted-E": (255, 0, 255),
}


def pixels(a, color):
    """Select pixels matching a case color, including pale marker faces."""
    # Take saturated pixels, including pale marker faces drawn with 80% opacity.
    return np.logical_and.reduce(
        [
            a[:, :, i] > 210 if val == 255 else a[:, :, i] < 100
            for i, val in enumerate(color)
        ]
    )


def write(name, columns, rows):
    """Save a table with a header and stable line endings."""
    with (OUT / f"{name}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


def spectral(figures):
    """Sample the normalized Figure 1b curves on a log diameter grid."""
    a = np.asarray(Image.open(figures[0]))
    rows = []
    xref, decade = 2882.0, 979.0
    for case, color in cases.items():
        mask = pixels(a[70:2708, 2660:4450], color)
        for d in np.geomspace(0.583, 40.679, 161):
            x = int(round(xref + decade * np.log10(d))) - 2660
            if not 1 <= x < mask.shape[1] - 1:
                continue
            yy = np.where(mask[:, x])[0] + 70
            if not yy.size:
                continue
            # Exclude x where a vertical slice spans two separated segments.
            if np.max(np.diff(yy), initial=0) > 5:
                continue
            val = (2705.0 - np.median(yy)) * 2 / (2705.0 - 70.0)
            rows.append((case, f"{d:.5f}", f"{max(0, val):.5f}"))
    write("spectra", ["case", "diameter_um", "normalized_dndlogd"], rows)
    for c in cases:
        s = np.array([(float(d), float(v)) for case, d, v in rows if case == c])
        print(
            c,
            "spectrum",
            s.shape,
            s[0],
            s[-1],
            np.trapezoid(s[:, 1], np.log10(s[:, 0])),
        )


def profile(figures):
    """Locate Figure 2a circular symbols and trace Figure 2b retrievals."""
    a = np.asarray(Image.open(figures[1]))
    sig = []
    ret = []
    for case, color in cases.items():
        mask = pixels(a[60:3305, 285:3433], color)
        # Remove internal legend (contains one symbol for each data color).
        mask[2641 - 60 : 3143 - 60, 2548 - 285 :] = False
        rc = 18
        rr = 26
        rg = np.arange(-rr, rr + 1)
        norm = (rg[:, None] ** 2 + rg[None, :] ** 2) ** 0.5
        disk = norm <= rc
        ring = (norm > 20) & (norm < 26)
        weights = disk / disk.sum() - ring / ring.sum()
        for j in range(67):
            h = 0.015 * j
            y = round(3272 - 3174 * h) - 60
            vals = mask[y - rr : y + rr + 1, :].astype("f")
            score = correlate(
                vals, weights.astype("f"), mode="valid", method="fft"
            )[0]
            x0 = np.argmax(score)
            if score[x0] < 0.52:
                print("skip mark", case, h, round(score[x0], 2))
                continue
            x = x0 + rr + 285
            sig.append(
                (case, f"{h:.3f}", f"{(x - 314) * 10000 / (3430 - 314):.1f}")
            )
        mask = pixels(a[97:3274, 4415:7532], color)
        for h in np.arange(0.015, 1.0, 0.015):
            y = round(3272.0 - 3174 * h) - 97
            xs = np.where(mask[y])[0] + 4415
            if not len(xs):
                continue
            # The calibration circles near 0.66 m are read separately.
            if (
                np.ptp(xs) > 90
                or abs(h - 0.66) < 0.012
                or max(np.diff(xs), default=0) > 7
            ):
                continue
            x = np.median(xs)
            ret.append(
                (case, f"{h:.3f}", f"{(x - 4415) * 0.4 / (7530 - 4415):.5f}")
            )
    write(
        "lidar_profiles", ["case", "height_m", "range_corrected_signal_m2"], sig
    )
    write(
        "retrieved_extinction",
        ["case", "height_m", "retrieved_extinction_m1"],
        ret,
    )
    for c in cases:
        print(
            c, sum(row[0] == c for row in sig), sum(row[0] == c for row in ret)
        )


def scalar_and_bins(figures):
    """Read plotted moments and integrate spectra into model bins."""
    a = np.asarray(Image.open(figures[0]))
    groups = [
        ("clean-B", 5272, 0, 11, 140, 0.450),
        ("clean-E", 5272, 1, 13, 142, 0.474),
        ("polluted-B", 6549, 0, 305, 1562, 0.486),
        ("polluted-E", 6549, 1, 440, 1634, 0.477),
    ]
    spec = np.genfromtxt(
        OUT / "spectra.csv",
        names=True,
        dtype=None,
        encoding="utf-8",
        delimiter=",",
    )
    scalars = []
    integrals = []

    def marker_y(column, condition, color, start, stop):
        mask = (a[start:stop, column, :] == color).all(-1)
        runs = [
            k[0]
            for k in find_objects(label(mask)[0])
            if k[0].stop - k[0].start >= 20
        ]
        if len(runs) != 2:
            raise ValueError("Expected two separated scalar markers.")
        run = runs[condition]
        return start + (run.start + run.stop - 1) / 2

    for case, x, j, nh, nc, disp in groups:
        lw = (579 - marker_y(x, j, (0, 0, 255), 75, 570)) * 400 / 509
        dm = 4 + (1288 - marker_y(x, j, (255, 0, 0), 781, 1284)) * 8 / 510
        scalars.append((case, nh, nc, disp, f"{lw:.1f}", f"{dm:.2f}"))
        sub = spec[spec["case"] == case]
        ld = np.log10(sub["diameter_um"])
        val = sub["normalized_dndlogd"]
        for lo, hi, count, n in [(0.583, 2.0, nh, 32), (2.0, 40.679, nc, 80)]:
            edges = np.geomspace(lo, hi, n + 1)
            nums = []
            for left, right in zip(edges[:-1], edges[1:], strict=True):
                xl, xr = np.log10([left, right])
                mesh = np.r_[xl, ld[(ld > xl) & (ld < xr)], xr]
                nums.append(
                    trapezoid(np.interp(mesh, ld, val, left=0, right=0), mesh)
                )
            nums = count * np.array(nums) / sum(nums)
            for left, right, num in zip(
                edges[:-1], edges[1:], nums, strict=True
            ):
                integrals.append(
                    (
                        case,
                        f"{left:.9f}",
                        f"{right:.9f}",
                        f"{np.sqrt(left * right):.9f}",
                        f"{num:.10f}",
                    )
                )
    write(
        "microphysics",
        [
            "case",
            "haze_number_cm3",
            "cloud_number_cm3",
            "relative_dispersion",
            "liquid_water_mg_m3",
            "mean_cloud_diameter_um",
        ],
        scalars,
    )
    write(
        "spectra_bins",
        [
            "case",
            "diameter_lower_um",
            "diameter_upper_um",
            "diameter_um",
            "number_cm3",
        ],
        integrals,
    )


def plot_markers(figures):
    """Read Figure 2 peak stars and WELAS reference circles."""
    a = np.asarray(Image.open(figures[1]))

    def center(x, y, r):
        # Each symbol has a dark outline, isolated in this local plot window.
        yy, xx = np.where(
            a[y - r : y + r + 1, x - r : x + r + 1].max(axis=-1) < 25
        )
        return x - r + (xx.min() + xx.max()) / 2, y - r + (
            yy.min() + yy.max()
        ) / 2

    with (OUT / "lidar_profiles.csv").open() as f:
        reader = csv.reader(f)
        fields = next(reader)
        rows = list(reader)
    anchors = []
    for case, (x, h, anchor_x) in zip(
        cases,
        [
            (942, 0.765, 4787),
            (805, 0.765, 4703),
            (3135, 0.780, 6125),
            (2421, 0.75, 5841),
        ],
        strict=True,
    ):
        star_x, _ = center(x, round(3272 - 3174 * h), 62)
        rows = [r for r in rows if r[0] != case or abs(float(r[1]) - h) > 0.001]
        rows.append((case, f"{h:.3f}", f"{(star_x - 314) * 10000 / 3116:.1f}"))
        x, y = center(anchor_x, 1177, 40)
        anchors.append(
            (
                case,
                0.65,
                f"{(3272 - y) / 3174:.3f}",
                f"{(x - 4415) * 0.4 / 3115:.5f}",
            )
        )
    write(
        "lidar_profiles",
        fields,
        sorted(rows, key=lambda r: (tuple(cases).index(r[0]), float(r[1]))),
    )
    write(
        "welas_extinction_reference",
        [
            "case",
            "reported_height_m",
            "plotted_height_m",
            "welas_mie_extinction_m1",
        ],
        anchors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path)
    args = parser.parse_args()
    if (
        sha256(args.manuscript.read_bytes()).hexdigest()
        != "dd46c7926dceb5e11e360d872dc9dfefe6d1e718afc65bbbb0f03179c6f094e6"
    ):
        raise ValueError(
            "The pixel calibration needs the exact DOE manuscript in README.md."
        )
    with TemporaryDirectory() as temp:
        prefix = Path(temp) / "figure"
        pdfimages = shutil.which("pdfimages")
        if pdfimages is None:
            raise RuntimeError("Poppler pdfimages is required.")
        subprocess.run(  # noqa: S603 -- fixed tool and hash-checked input
            [
                pdfimages,
                "-f",
                "15",
                "-l",
                "16",
                "-png",
                str(args.manuscript),
                str(prefix),
            ],
            check=True,
        )
        figures = [
            prefix.with_name("figure-000.png"),
            prefix.with_name("figure-002.png"),
        ]
        spectral(figures)
        profile(figures)
        scalar_and_bins(figures)
        plot_markers(figures)
