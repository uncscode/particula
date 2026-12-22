"""Read numerical observations from a local copy of the journal article.

The local copy is not bundled or downloaded. Use Poppler with the ten-page
journal layout for DOI 10.1021/acs.analchem.6c04225. Coordinates and
palette samples are specific to that layout. No artwork is kept.
"""

import re
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import polars as pl
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates
from scipy.signal import correlate
from scipy.spatial.distance import cdist


def markers(file):
    """Recover the 37 symbols and the reference grid on page five."""
    shape = {
        31: (5, "soot"),
        79: (4, "BBOA"),
        14: (5, "HOPG"),
        48: (6, "mixed"),
        65: (13, "tar"),
    }
    marks = []
    xg = []
    yg = []
    for e in ET.parse(file).iter():  # noqa: S314 (local Poppler geometry)
        if not e.tag.endswith("path") or not e.get("fill", "").startswith(
            "rgb("
        ):
            continue
        col = int(float(e.get("fill").split("(")[1].split("%")[0]))
        if col not in shape:
            continue
        z = np.array(
            [float(x) for x in re.findall(r"-?[0-9.]+", e.get("d"))]
        ).reshape(-1, 2)
        x, y = z.min(axis=0)
        w, h = np.ptp(z, axis=0)
        if not 330 < x < 553 or not 60 < y < 202:
            continue
        if col == 31 and h > 130 and w < 0.2:
            xg.append(x + w / 2)
        if col == 31 and w > 208 and h < 0.2:
            yg.append(y + h / 2)
        if len(z) != shape[col][0] or w > 5 or h > 5:
            continue
        if 349 < x < 350 and 66 < y < 106:
            continue  # legend
        marks.append(
            (shape[col][1], x + w / 2, y + h / 2, z[:-1, 1].mean(), y, h)
        )
    np.testing.assert_equal((len(xg), len(yg)), (10, 6))

    mx, bx = np.polyfit(np.arange(10) / 10, sorted(xg), 1)
    my, by = np.polyfit(np.arange(-1, 5) / 10, sorted(yg, reverse=True), 1)

    np.testing.assert_equal(len(marks), 37)
    for i, (label, x, y, _c, t, h) in enumerate(marks):
        # Keep an alternative center for triangular symbols.
        ctr = t + 2 * h / 3 if label == "BBOA" else y
        yield dict(
            order=i + 1,
            symbol=label,
            x=x,
            y=y,
            height=h,
            ratio=(x - bx) / mx,
            si=(y - by) / my,
            center_si=(ctr - by) / my,
        )


def trace(a, panel, kind="blue"):
    """Read color-selected ordinates, excluding labels and insets."""
    x0 = 101.2 + 960.23 * panel
    r, g, b = a.transpose(2, 0, 1).astype(float)
    if kind == "blue":
        m = (b > r + 36) & (b > g + 20) & (b > 130)
    else:
        m = (g > r + 50) & (g > b + 10) & (b > 45) & (b < 210)
    h, w = a.shape[:2]
    x = np.arange(w)
    use = (x > x0 + 2) & (x < x0 + 798)
    m &= use[None, :]
    # avoid inset and labels (window inside the particle map)
    m[215:, int(x0 + 280) : int(x0 + 540)] = False
    m[755:] = False
    y, x = np.nonzero(m)
    uniq = np.unique(x)
    lum = np.array([np.median(y[x == c]) for c in uniq])
    e = 278 + (uniq - x0) * 42 / 799.8
    od = (754.35 - lum) / 658.7
    return e, od


def anchored(f):
    """Interpolate the two displayed traces to the journal energy grid."""
    a = np.asarray(Image.open(f))
    q = []
    for panel in [0, 1]:
        for kind in ("blue", "green"):
            e, od = trace(a, panel, kind)
            eg = np.arange(278, 320.001, 0.1)
            o = np.interp(eg, e, od)
            o[eg < 283] = 0
            for ek, ok in zip(eg, o, strict=True):
                q.append(
                    dict(kind=kind, panel=panel + 1, energy=round(ek, 1), od=ok)
                )
    return pl.DataFrame(q)


left = np.array([[255, 255, 255], [0, 180, 0], [255, 0, 0], [0, 0, 255]])
right = np.array(
    [[255, 255, 255], [0, 180, 0], [79, 79, 79], [0, 0, 255], [222, 155, 0]]
)
regions = {
    "4a": (4, (140, 64, 340, 270), (528, 64, 727, 270)),
    "4b": (4, (100, 340, 324, 682), (500, 340, 727, 682)),
    "5a": (5, (146, 96, 839, 711), (862, 96, 1554, 711)),
    "5b": (5, (146, 744, 839, 1527), (862, 744, 1554, 1527)),
    "5c": (5, (146, 1559, 839, 1978), (862, 1559, 1554, 1978)),
    "5ab": (5, (372, 98, 559, 380), (1087, 98, 1270, 380)),
}


def phase(a, pmin, pmax):
    """Find the dominant edge period and phase in a rendering."""
    x = np.arange(len(a)) + 0.5
    n = 2**16
    f = np.fft.rfftfreq(n)
    spec = abs(np.fft.rfft(a, n=n))
    i = np.argmax(spec * ((f >= 1 / pmax) & (f <= 1 / pmin)))
    z = (a * np.exp(2j * np.pi * f[i] * x)).sum()
    return 1 / f[i], np.angle(z) / (2 * np.pi * f[i]), abs(z) / a.sum()


def grid(c, pmin=2.5, pmax=4.5):
    """Read column and row periods independently."""
    for i in (1, 0):
        a = np.abs(np.diff(c, axis=i)).sum(axis=(1 - i, 2))
        yield phase(a, pmin, pmax)


def crop(root, n, r):
    """Read a rectangular panel in RGB coordinates."""
    return np.asarray(Image.open(root / f"fig-{n:03d}.png").crop(r), float)


def image(root, key, side):
    """Mask the legend and other non-particle artwork."""
    n, left_crop, right_crop = regions[key]
    a = crop(root, n, right_crop if side else left_crop)
    if key == "5c":
        a[321:, 445:] = 255
    if key == "4b":
        if side:
            a[157:191, :30] = 255
        if not side:
            a[120:245, :35] = 255
        if not side:
            a[300:330, 175:] = 255
    return a


def down(root, key, side, sx=0, sy=0, method="linear", ret=False):
    """Classify samples at inferred site centers by palette distance."""
    pal = right if side else left
    a = image(root, key, side)
    periods = list(grid(a))
    coords = []
    for i, k in enumerate([sx, sy]):
        p, b, amp = periods[i]
        coords.append(np.arange(b + p / 2 + k, a.shape[1 - i], p))
    sample_grid = np.meshgrid(*coords[::-1], indexing="ij")
    u = np.stack(
        [
            map_coordinates(
                x,
                sample_grid,
                mode="nearest",
                order={"linear": 1, "near": 0, "cubic": 3}[method],
            )
            for x in a.transpose(2, 0, 1)
        ],
        -1,
    )
    if ret:
        return u
    return np.argmin(cdist(u.reshape(-1, 3), pal), axis=1).reshape(
        sample_grid[0].shape
    )


def align(fixed, moving):
    # best integer translation by maximum overlap
    """Find the integer translation with greatest support overlap."""
    c = correlate(fixed.astype(float), moving.astype(float), mode="full")
    return (
        np.array(np.unravel_index(c.argmax(), c.shape))
        - np.array(moving.shape)
        + 1
    )


def project(a, shape, dyx):
    """Translate an array into a zero-padded frame without wrapping."""
    t = np.zeros(shape, dtype=a.dtype)
    y, x = np.indices(a.shape)
    y += dyx[0]
    x += dyx[1]
    keep = (y >= 0) & (x >= 0) & (y < t.shape[0]) & (x < t.shape[1])
    t[y[keep], x[keep]] = a[keep]
    return t


def bins(file):
    """Read Fig. 2B at each bar or inverted triangle, in axis order."""
    im = np.array(Image.open(file), float)
    if im.shape != (743, 1850, 3):
        raise ValueError("Unexpected Figure 2")
    colors = im[np.arange(55, 290, 30), 1750]
    floor = [0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15]
    for i in range(37):
        x = round(1046 + 21.668 * i)
        sample = im[620:623, x - 1 : x + 2]
        if i >= 28:
            sample = im[622:624, x - 1 : x + 2]
        if i == 27:
            sample = im[634:637, x - 2 : x + 3]
        center = np.median(sample.reshape(-1, 3), axis=0)
        distance = np.linalg.norm(center - colors, axis=1)
        k = int(distance.argmin())
        empty = center[1] > 225
        lower = 0.0 if empty else floor[k]
        # Read heights as a cross-check only. Mask dashed reference lines
        # by requiring a continuous run of pixels of the bar's own color.
        matched = (
            np.linalg.norm(
                im[:639, x - 2 : x + 3].mean(axis=1) - colors[k], axis=1
            )
            < 15
        )
        height = 0.0
        if i < 28:
            runs = np.flatnonzero(
                np.convolve(matched, np.ones(3), mode="valid") == 3
            )
            height = (639 - runs.min()) / 615
        yield dict(
            panel=i + 1,
            x=x,
            floor=lower,
            distance=float(distance.min()),
            height=height,
        )


def read_sites(root):
    """Read both panels independently. Align on the shared carbon support."""
    rows = []
    maps = []
    perturb = []
    for key in ["4a", "4b"]:
        t = down(root, key, 1)
        m = np.isin(t, [2, 4])
        a = down(root, key, 0)
        prior = project(a, t.shape, align(m, a == 2))
        if not (
            np.array_equal(prior == 2, m) and np.array_equal(prior > 0, t > 0)
        ):
            raise ValueError("Carbon supports disagree")
        distance = ndi.distance_transform_edt(np.pad(t > 0, 1))[1:-1, 1:-1]
        for y, x in zip(*np.where(t > 0), strict=True):
            r = dict(
                row=y, column=x, soot=int(t[y, x] == 2), edge=distance[y, x]
            )
            if m[y, x]:
                rows.append(dict(panel=key, **r))
            if key == "4b":
                maps.append(
                    dict(
                        row=y,
                        column=x,
                        eligible=int(m[y, x]),
                        soot=r["soot"],
                        edge=r["edge"],
                    )
                )
        for method in ["linear", "near", "cubic"]:
            for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
                for dx, dy in sorted(
                    {(a, b) for a in [-s, 0, s] for b in [-s, 0, s]}
                ):
                    rr = project(
                        down(root, key, 1, dx, dy, method), t.shape, [0, 0]
                    )
                    yy, xx = np.indices(t.shape)
                    zone = (yy - 44) ** 2 + (xx - 34) ** 2 <= 16
                    perturb.append(
                        dict(
                            panel=key,
                            method=method,
                            shift=s,
                            dx=dx,
                            dy=dy,
                            reassigned=((t != rr) & m).sum(),
                            support=(np.isin(rr, [2, 4]) != m).sum(),
                            disk=((rr == 2) & zone & m).sum()
                            if key == "4b"
                            else None,
                        )
                    )
    return {
        "sites": pl.DataFrame(rows),
        "flaming": pl.DataFrame(maps),
        "site_errors": pl.DataFrame(perturb, infer_schema_length=None),
    }


def collage(root):
    """Sensitivity of apparent foreground area to gray-edge blending."""

    def labels(c, colors):
        return cdist(c.reshape(-1, 3), colors).argmin(1).reshape(c.shape[:2])

    for key in ["4a", "4b", "5a", "5b", "5c"]:
        a = image(root, key, 1)
        b = image(root, key, 0)
        i, j = labels(a, right), labels(b, left)
        offset = align(i > 0, j > 0)
        old = project(j, i.shape, offset)
        ec = old == 2
        for threshold in [-1, 0, 15, 30, 45, 60]:
            yes = i == 2
            if threshold >= 0:
                yes &= (
                    (a[:, :, 2] >= threshold)
                    & (a[:, :, 1] < 145)
                    & (a[:, :, 0] < 165)
                )
            yield dict(
                panel=key,
                b_min=threshold,
                gray=yes.sum(),
                gold=(i == 4).sum(),
                prior=ec.sum(),
                fraction=yes.sum() / (yes.sum() + (i == 4).sum()),
                within=yes[ec].mean(),
                different=(np.isin(i, [2, 4]) != ec).sum() / ec.sum(),
            )


def extract(root, out):
    """Convert rendered article observations into independent CSVs."""
    t = read_sites(root)
    t.update(
        anchors=anchored(root / "fig-002.png"),
        fig3=pl.DataFrame(list(markers(root / "page5.svg"))),
        palette=pl.DataFrame(list(bins(root / "fig-003.png"))),
        collage=pl.DataFrame(list(collage(root))),
    )
    for key, table in t.items():
        table.write_csv(out / (key + ".csv"))
        print(key, table.height)


def read_paper(source, out):
    """Read a supplied trusted local file using Poppler in scratch space."""
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for cmd in [
            ["pdfimages", "-png", source.resolve(), root / "fig"],
            [
                "pdftocairo",
                "-f",
                "5",
                "-l",
                "5",
                "-svg",
                source.resolve(),
                root / "page5.svg",
            ],
        ]:
            subprocess.run(cmd, check=True)  # noqa: S603 (fixed Poppler utilities)
        extract(root, out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    read_paper(args.pdf, args.out)
