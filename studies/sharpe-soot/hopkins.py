"""Recover a separate set of source curves from Hopkins et al. (2007).

Each hand-set window limits the search to the correct vertically offset
line. The closest visible point replaces a missing right endpoint.
"""

import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image


def panel(root, n):
    """Join the grayscale raster strips of one figure."""
    raw = [
        np.array(Image.open(root / f"hopkins-{i:03}.png").convert("L")).astype(
            float
        )
        for i in {3: [0, 1], 4: [2, 3, 4], 5: [5]}[n]
    ]
    return np.vstack(raw)


def axis(n):
    """Return the x coordinates of ticks at 280 and 320 eV."""
    return {3: (60.45, 496.7), 4: (52.55, 489.35), 5: (75.2, 512.2)}[n]


def xpixel(n, e):
    """Map photon energy to a continuous column coordinate."""
    x, y = axis(n)
    return x + (e - 280) * (y - x) / 40


LABELS = {
    3: [
        "amorphous carbon",
        "Palas soot",
        "diesel",
        "methane",
        "ethylene",
        "hexane",
        "micronized",
        "heated",
        "HOPG",
    ],
    4: [
        "Flagstaff",
        "Yosemite",
        "ACE Asia c",
        "ACE Asia d",
        "MILAGRO e",
        "MILAGRO f",
        "MILAGRO g",
        "MILAGRO h",
        "MILAGRO i",
        "NIST j",
        "NIST k",
        "NIST l",
    ],
    5: ["aquatic NOM", "humic acid", "fulvic acid"],
}
WINDOWS = {
    3: [
        [568, 526, 462, 421, 372, 324, 254, 205, 149],
        [506, 454, 399, 343, 310, 246, 198, 136, 83],
        [498, 465, 404, 350, 308, 249, 195, 135, 74],
        [518, 477, 417, 372, 323, 275, 204, 155, 96],
        [520, 478, 420, 374, 325, 275, 206, 157, 101],
    ],
    4: [
        [953, 890, 803, 725, 598, 557, 457, 407, 356, 247, 198, 139],
        [821, 760, 684, 628, 473, 430, 345, 310, 258, 147, 76, 34],
        [844, 780, 694, 626, 502, 461, 358, 317, 263, 153, 88, 38],
        [862, 798, 714, 639, 522, 487, 384, 335, 284, 165, 113, 56],
        [867, 806, 718, 643, 527, 490, 388, 338, 288, 167, 118, 59],
    ],
    5: [
        [367, 224, 152],
        [204, 70, 32],
        [240, 96, 43],
        [263, 124, 53],
        [271, 127, 54],
    ],
}


def extract(c, n, e, y, tol=5):
    """Estimate a local line center and flag missing endpoints."""
    xx = xpixel(n, e)
    xlo = int(xx - 26 if e == 320 else xx - 6)
    xhi = int(xx + 1 if e == 320 else xx + 7)
    pts = []
    for x in range(xlo, xhi + 1):
        lo = y - tol
        a = c[lo : y + tol + 1, x]
        w = np.maximum(240 - a, 0)
        if w.sum() < 80:
            continue
        pts.append([x, np.average(np.arange(len(w)), weights=w) + lo])
    a = np.asarray(pts)
    i = np.argsort(abs(a[:, 0] - xx))[:7]
    z = a[i]
    return np.interp(xx, *a.T), np.ptp(z[:, 1]), np.min(np.abs(z[:, 0] - xx))


def metric(z):
    """Return chord excess at 307 eV divided by the edge step."""
    b, u, g, v, j = z
    return (0.57142857142857 * u + 0.42857142857143 * v - g) / (b - j)


def table(root):
    """Read shoulder contrast with energy and line-location checks."""
    for n, arr in WINDOWS.items():
        img = panel(root, n)
        for i, w in enumerate(np.array(arr).T):

            def score(shift, img=img, n=n, w=w):
                return [
                    extract(img, n, e + shift if 285 < e < 318 else e, y)
                    for e, y in zip([281.5, 301, 307, 315, 320], w, strict=True)
                ]

            h, spread, dx = np.array(score(0)).T
            k = metric(h)
            s = [
                metric(np.array(score(j))[:, 0])
                for j in [-0.2, -0.1, 0, 0.1, 0.2]
            ]
            low = (k * (h[0] - h[-1]) - 2) / (
                h[0] - h[-1] + np.sign(k * (h[0] - h[-1]) - 2) * 2
            )
            hi = (k * (h[0] - h[-1]) + 2) / (
                h[0] - h[-1] - np.sign(k * (h[0] - h[-1]) + 2) * 2
            )
            yield dict(
                n=n,
                label=chr(ord("a") + i),
                name=LABELS[n][i],
                y0=h[0],
                u=h[1],
                g=h[2],
                v=h[3],
                j=h[4],
                gap=dx[-1],
                width=h[0] - h[-1],
                value=k,
                lo=low,
                hi=hi,
                slo=min(s),
                shi=max(s),
            )


def estimate(z):
    """Compute two aromatic gates and an approximate index."""
    b, a, c, g, j, p = z
    return np.array(
        [
            (b - a) / (b - j) / 2.338,
            (b - a) / (b - j) * 0.4512 / 0.8656,
            (c - g) / (2 * b - c - g) * (b - a) / (b - j) * (b - g) / (b - p),
        ]
    )


def audit(root):
    """Enumerate small shifts on two additional reference spectra."""
    a = panel(root, 3)
    for i, (key, y1, y2, em, ym) in enumerate(
        [("amorphous", 533, 538, 307, 498), ("Palas", 468, 460, 292.5, 442)]
    ):
        for shift in np.arange(-0.3, 0.31, 0.1):
            y0, _u, g, _v, j = (
                WINDOWS[3][0][i],
                WINDOWS[3][1][i],
                WINDOWS[3][2][i],
                WINDOWS[3][3][i],
                WINDOWS[3][-1][i],
            )
            x = [
                extract(
                    a,
                    3,
                    e + (shift if k in [1, 2, 3] else 0),
                    h,
                    12 if k in [1, 2] else 6,
                )[0]
                for k, (e, h) in enumerate(
                    zip(
                        [281.5, 285.4, 288.5, 307, 320, em],
                        [y0, y1, y2, g, j, ym],
                        strict=True,
                    )
                )
            ]
            var = np.stack(
                [
                    estimate(np.array(x) + np.array(dx))
                    for dx in itertools.product([-1, 1], repeat=6)
                ]
            )
            p, q, r = estimate(x)
            yield dict(
                material=key,
                offset=round(shift, 2),
                point=p,
                alternative=q,
                si=r,
                min_gate=var[:, 0].min(),
                max_gate=var[:, 0].max(),
                min_si=var[:, 2].min(),
                max_si=var[:, 2].max(),
            )


def main(sources, out):
    """Process the local public PDF and retain derived values only."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        subprocess.run(  # noqa: S603 (local Poppler utility)
            [  # noqa: S607
                "pdfimages",
                "-f",
                "29",
                "-l",
                "31",
                "-png",
                (sources / "hopkins.pdf").resolve(),
                root / "hopkins",
            ],
            check=True,
        )
        pl.DataFrame(list(table(root))).write_csv(out / "hopkins.csv")
        pl.DataFrame(list(audit(root))).write_csv(out / "hopkins_extra.csv")
