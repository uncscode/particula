"""External optical checks using the vector figures in Forestieri et al.

The source uses volume-equivalent diameter in nm. Figures 2 and 5 give
absorption in square metres on log10 scales. Figures 4 and 6 give
single-scattering albedo by size bin. No pairing of plotted values.
"""

import re
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import polars as pl

from optics import sphere


def paths(file):
    """Send Cairo coordinates to the same page frame in PDF points."""
    root = ET.parse(file)  # noqa: S314 (local output of Poppler)
    for p in root.findall(".//{*}path"):
        if "transform" not in p.attrib:
            continue

        def numbers(key, p=p):
            return np.array(
                [
                    float(x)
                    for x in re.findall(r"-?(?:[0-9]*\.)?[0-9]+", p.attrib[key])
                ]
            )

        a, b, c, d, x, y = numbers("transform")
        z = numbers("d")
        if len(z) not in [6, 10, 28]:
            continue
        xy = z.reshape(-1, 2) @ np.array([[a, b], [c, d]]) + np.array([x, y])
        u, v = xy.min(0)
        w, t = xy.max(0)
        yield (
            len(xy),
            p.get("fill"),
            p.get("stroke"),
            (u + w) / 2,
            (v + t) / 2,
            w - u,
            t - v,
        )


def point_table(root):
    """Calibrate plotted centers from tick lines, dropping the legend."""
    for size, f, _, x, y, dx, _ in paths(root / "8.svg"):
        if size != 14 or dx > 2.97:
            continue
        if f.startswith("rgb(0%, 79."):
            fig, wave, top = "2b", 532, 166.535
        elif f.startswith("rgb(99.") and "66." in f:
            fig, wave, top = "2c", 630, 262.066
        else:
            continue
        bot = 251.016 if wave == 532 else 346.543
        d = 50 + 200 * (x - 126.672) / (235.133 - 126.672)
        z = -12.5 - 3 * (y - top) / (bot - top)
        yield fig, "methane", "combined", wave, x, y, d, z
    for size, f, _, x, y, _, _ in paths(root / "13.svg"):
        if size != 14 or not 232.4 < y < 338.34 or not 109.69 < x < 219.84:
            continue
        d = 40 + 120 * (x - 117.57) / (211.969 - 117.57)
        z = -13 - 3 * (y - 232.402) / (338.34 - 232.402)
        label = "light" if "99.59" in f else "dark"
        yield "5d", "ethylene", label, 532, x, y, d, z


def box_table(root):
    """Identify hollow rectangles and match each median at the same x."""
    for pg, fig, fuel, x0, x2, y0, slope in [
        (
            11,
            "4a",
            "methane",
            355.551,
            533.68,
            295.852,
            0.4 / (295.852 - 174.113),
        ),
        (
            15,
            "6a",
            "ethylene",
            87.699,
            275.707,
            221.738,
            0.6 / (247.199 - 94.566),
        ),
    ]:
        marks = list(paths(root / f"{pg}.svg"))
        for n, f, s, x, y, w, h in marks:
            if not (
                n == 5
                and f == "none"
                and 3.1 < w < 3.4
                and 1 < h < 37
                and x0 < x < x2
                and y0 - 112 < y < y0 + 12
            ):
                continue
            (med,) = [
                b
                for count, _, c, a, b, u, v in marks
                if count == 3
                and c == s
                and abs(a - x) < 0.12
                and abs(w - u) < 0.12
                and v < 0.01
                and abs(y - b) <= h / 2 + 0.1
            ]
            color = (
                "black"
                if s.startswith("rgb(0%")
                else ("red" if s.startswith("rgb(99") else "grey")
            )
            xp = 2 * (x - x0) / (x2 - x0)
            k = round(xp / 0.18) * 0.18
            yield dict(
                figure=fig,
                fuel=fuel,
                color=color,
                x_pt=x,
                y_pt=med,
                position=xp,
                center=k,
                wave=532,
                lower=(y0 - y - h / 2) * slope,
                median=(y0 - med) * slope,
                upper=(y0 - y + h / 2) * slope,
            )


def extract(source, target):
    """Rebuild the two observational tables from the open article."""
    with tempfile.TemporaryDirectory() as folder:
        r = Path(folder)
        for page in ["8", "11", "13", "15"]:
            subprocess.run(  # noqa: S603 (pinned PDF, fixed flags)
                [  # noqa: S607 (Poppler from PATH)
                    "pdftocairo",
                    "-f",
                    page,
                    "-l",
                    page,
                    "-svg",
                    source / "forestieri.pdf",
                    r / (page + ".svg"),
                ],
                check=True,
            )
        t = pl.DataFrame(
            list(point_table(r)),
            orient="row",
            schema="figure fuel series wave x_pt y_pt diameter log_m2".split(),
        )
        b = pl.DataFrame(list(box_table(r)))
        if t.height != 219 + 169 + 82 or b.height != 15:
            raise ValueError((t.height, b.height))
        t.write_csv(target / "seed_abs.csv")
        b.write_csv(target / "seed_albedo.csv")


def compare(folder):
    """Compare at reported sizes and throughout each nominal size bin."""
    t = pl.read_csv(folder / "witnesses.csv")
    a = pl.read_csv(folder / "seed_abs.csv")
    b = pl.read_csv(folder / "seed_albedo.csv")
    estimates = []
    bins = []
    for wave in [532, 630]:
        for r in t.filter(wave=wave).iter_rows(named=True):
            m = r["core_n"] + 1j * r["core_k"]
            model = r["model"]
            for values in a.filter(wave=wave).partition_by("figure"):
                d = values["diameter"].to_numpy()
                meas = 10 ** values["log_m2"].to_numpy()
                ratio = sphere(d, wave, m)[0] / meas
                for lo, hi in [(75, 110), (60, 135), (50, 150)]:
                    v = ratio[(d >= lo) & (d <= hi)]
                    q = np.quantile(v, [0, 0.25, 0.50, 0.75, 1])
                    estimates.append(
                        dict(
                            model=model,
                            figure=values["figure"][0],
                            wave=wave,
                            low=lo,
                            high=hi,
                            count=len(v),
                            minimum=q[0],
                            q25=q[1],
                            median=q[2],
                            q75=q[3],
                            maximum=q[4],
                            within=np.mean(abs(v - 1) <= 0.2),
                        )
                    )
            if wave != 532:
                continue
            for item in b.iter_rows(named=True):
                d = (
                    (item["center"] + np.linspace(-0.09, 0.09, 101))
                    * wave
                    / np.pi
                )
                ab, ex = sphere(d, wave, m)
                albedo = 1 - ab / ex
                mid = albedo[50]
                obs = item["median"]
                ratio = (ex - ab) / ab
                lo = item["lower"]
                bins.append(
                    dict(
                        **item,
                        model=model,
                        diameter=d[50],
                        minimum=albedo.min(),
                        predicted=mid,
                        maximum=albedo.max(),
                        median_ratio=obs / (1 - obs) / ratio[50],
                        lower_ratio=lo / (1 - lo) / ratio.max(),
                    )
                )
    return estimates, bins


def main(folder):
    """Store measured group summaries separately from predictions."""
    a, b = compare(folder)
    pl.DataFrame(a).write_csv(folder / "seed_ratios.csv")
    pl.DataFrame(b).write_csv(folder / "seed_bins.csv")
