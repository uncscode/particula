"""Recover ranges of equal-particle summaries from overlapping TEM curves.

A visible stroke at a given column must be produced by at least one line.
Unresolved lines are never assigned identities, weights or smoothness.
"""

from itertools import product

import numpy as np
import polars as pl
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import brentq
from tables import read

N = {"X1": 5, "X2": 5, "X4": 4, "X5": 5}
TEMPS = [25, 50, 100, 200, 275, 313, 351, 389]
# Centres in Fig. S3 montage (zero-indexed), independent of the line plot.
CENTRES = {
    1: [(37, 187), (1269, 184)],
    2: [(74, 184), (1305, 183)],
    5: [(133, 281), (1360, 282)],
    3: [
        (78, 262),
        (256, 262),
        (432, 262),
        (605, 260),
        (782, 260),
        (955, 261),
        (1130, 260),
        (1307, 262),
    ],
    4: [
        (125, 202),
        (301, 202),
        (478, 203),
        (650, 202),
        (827, 202),
        (1001, 203),
        (1177, 202),
        (1353, 203),
    ],
}


def montage(folder):
    """Area-equivalent diameters of dark features at several contrasts."""
    image = np.array(
        Image.open(folder / "panel-002.jpg").convert("L"), dtype=float
    )
    rows = []
    for particle, centres in CENTRES.items():
        inside, a, b = (5, 16, 20) if particle == 4 else (2, 5, 8)
        y, x = np.mgrid[-b : b + 1, -b : b + 1]
        r = np.hypot(x, y)
        temps = TEMPS if len(centres) == 8 else (25, 389)
        for temp, (cx, cy) in zip(temps, centres, strict=True):
            z = image[cy - b : cy + b + 1, cx - b : cx + b + 1]
            core = np.median(z[r <= inside])
            shell = np.median(z[(r >= a) & (r <= b)])
            for weight in (0.35, 0.4, 0.5, 0.6, 0.65):
                threshold = core + weight * (shell - core)
                labels, _ = ndi.label(z < threshold)
                region = labels == labels[b, b]
                assert labels[b, b] > 0 and not (region & (r >= b)).any()
                rows.append(
                    dict(
                        temp_c=temp,
                        particle=particle,
                        x=cx,
                        y=cy,
                        weight=weight,
                        core=core,
                        shell=shell,
                        threshold=threshold,
                        area_px=region.sum(),
                        diameter_px=np.sqrt(4 * region.sum() / np.pi),
                    )
                )
    return pl.DataFrame(rows)


def pixels(temp):
    """Vary the sampling column and alpha threshold outside the ring."""
    offsets = (8, 10, 12) if temp == 389 else (9, 10, 12)
    return list(product(offsets, (80, 128, 170)))


def segments(folder, tem):
    """Take vertical nonzero runs to the left of each set of open circles."""
    rows = []
    for i, sample in enumerate(N):
        mask = np.asarray(Image.open(folder / f"panel-{2 * i + 1:03}.png"))
        for row in tem.filter(pl.col("sample") == sample).to_dicts()[1:]:
            start, stop = int(row["y1"]) - 10, int(row["y0"]) - 12
            variants = pixels(row["temp_c"])
            for offset, cut in variants:
                x = row["x"] - offset
                y = np.where(mask[start:stop, x] > cut)[0] + start
                runs = np.split(y, np.flatnonzero(np.diff(y) > 1) + 1)
                assert 1 <= len(runs) <= N[sample]
                for k, run in enumerate(runs):
                    rows.append(
                        dict(
                            sample=sample,
                            temp_c=row["temp_c"],
                            x=x,
                            offset=offset,
                            cut=cut,
                            run=k,
                            y_top=run[0],
                            y_bottom=run[-1],
                        )
                    )
    return pl.DataFrame(rows)


def bounds(prev, row, runs, error, power, extra_px=1.0):
    """Enclose a mean with no assumption about unresolved overlaps.

    In each run allow an additional pixel at each end for rasterization.
    Widen ring and segment readings before extrapolating from the
    complete range of possible previous marker values. The extrema-only
    inequality is another necessary condition and can be intersected.
    """
    n = N[row["sample"]]
    low = max(0.0, row["dmin"] - error)
    high = row["dmax"] + error
    emin = ((n - 1) * low**power + max(0.0, row["dmax"] - error) ** power) / n
    emax = ((n - 1) * high**power + (row["dmin"] + error) ** power) / n
    px = row["y0"] - row["y1"]
    lo, hi = [], []
    for run in runs:
        w = run["offset"] / (row["x"] - prev["x"])
        minimum = (row["y0"] - run["y_bottom"] - extra_px) / px - error
        maximum = (row["y0"] - run["y_top"] + extra_px) / px + error
        a = max(low, (minimum - w * (prev["dmax"] + error)) / (1 - w))
        b = min(high, (maximum - w * (prev["dmin"] - error)) / (1 - w))
        if a > b:
            raise ValueError((row, run, a, b))
        lo.append(a**power)
        hi.append(b**power)
    missing = n - len(runs)
    bottom = max(emin, (sum(lo) + missing * low**power) / n)
    top = min(emax, (sum(hi) + missing * high**power) / n)
    assert bottom <= top + 1e-10
    return dict(
        count=n,
        distinct=len(runs),
        extrema_lower=emin,
        extrema_upper=emax,
        lower=bottom,
        upper=top,
    )


def ranges(archive):
    """Main limits, proxy sensitivity and loss of separation with error."""
    tem = read(archive, "tem")
    strokes = read(archive, "segments")
    keys = ["sample", "temp_c", "offset", "cut"]
    groups = {
        k: g.to_dicts() for k, g in strokes.group_by(keys, maintain_order=True)
    }
    results = []
    endpoints = {}
    for sample in N:
        records = (
            tem.filter(pl.col("sample") == sample).sort("temp_c").to_dicts()
        )
        for prev, row in zip(records[:-1], records[1:], strict=True):
            t = row["temp_c"]
            variants = pixels(t)
            for offset, cut in variants:
                key = (sample, t, offset, cut)
                runs = groups[key]
                if t in (200, 389):
                    endpoints[sample, t, offset, cut] = (prev, row, runs)
                for e, p in product((0.0, 0.015, 0.025, 0.05), (1, 2, 3)):
                    results.append(
                        dict(
                            zip(keys, key, strict=True),
                            error=e,
                            power=p,
                            **bounds(prev, row, runs, e, p),
                        )
                    )
    tipping = []
    for t, off, cut, p in [
        (temp, o, c, power)
        for temp in (200, 389)
        for o, c in pixels(temp)
        for power in (1, 2, 3)
    ]:

        def difference(error, t=t, off=off, cut=cut, p=p):
            x1 = bounds(*endpoints["X1", t, off, cut], error, p)
            x2 = bounds(*endpoints["X2", t, off, cut], error, p)
            return x2["lower"] - x1["upper"]

        tipping.append(
            dict(
                temp_c=t,
                offset=off,
                cut=cut,
                power=p,
                nominal=difference(0.0),
                tipping=brentq(difference, 0.0, 0.3),
            )
        )
    return {"ranges": pl.DataFrame(results), "gaps": pl.DataFrame(tipping)}


def ordering(archive):
    """Conditional challenge using the largest displayed X2 particle.

    A common evaporation law gives q_small <= q_large for the survival
    fraction q of one removable pool. With a persistent fraction f, the
    mass ratio is R = f + (1-f)q. Positive R_small - R_large is therefore
    no larger than f_small - f_large. This is a model requirement only.
    """
    tem = read(archive, "tem")
    chart = tem.filter(
        (pl.col("sample") == "X2") & (pl.col("temp_c") == 389)
    ).row(0, named=True)
    montage = read(archive, "montage")
    initial = montage.filter(pl.col("temp_c") == 25)
    small = initial.filter(pl.col("particle") != 4)["diameter_px"].max()
    big = initial.filter(pl.col("particle") == 4)["diameter_px"].min()
    final = montage.filter(
        (pl.col("temp_c") == 389) & (pl.col("particle") == 4)
    )["diameter_px"].max()
    smallest_final = montage.filter(
        (pl.col("temp_c") == 389) & (pl.col("particle") == 4)
    )["diameter_px"].min()
    rows = []
    for px, error, scale in product(
        (0.0, 0.5, 1.0, 1.5, 2.0), (0.015, 0.025, 0.05), (1.0, 0.98)
    ):
        # Worst opposite errors, independent endpoint segmentation thresholds.
        # Smaller objects remain absolutely smaller under monotone shrinking.
        assert (small + px) < (smallest_final - px)
        a = chart["dmax"] - error
        b = (final + px) / (big - px) / scale
        gap = max(0.0, a**3 - b**3)
        rows.append(
            dict(
                px=px,
                error=error,
                scale=scale,
                max_small_initial=small,
                min_large_initial=big,
                max_large_final=final,
                smaller_min_ratio=a,
                largest_max_ratio=b,
                diameter_gap=a - b,
                mass_gap=gap,
                minimum_stable=gap / (1 - b**3) if gap > 0 else 0.0,
                shape_ratio=(a / b) ** 3,
                reversal_px=(a * scale * big - final) / (1 + a * scale),
            )
        )
    weights = []
    for (weight,), g in montage.group_by("weight", maintain_order=True):
        endpoint = g.filter(pl.col("temp_c").is_in([25, 389]))
        d = (
            endpoint.sort("temp_c", "particle")["diameter_px"]
            .to_numpy()
            .reshape(2, 5)
        )
        weights.append(
            dict(
                weight=weight,
                largest_share=d[0, 3] ** 3 / np.sum(d[0] ** 3),
                ratio_of_sums=np.sum(d[1] ** 3) / np.sum(d[0] ** 3),
                mean_ratio=np.mean((d[1] / d[0]) ** 3),
            )
        )
    return {"rank": pl.DataFrame(rows), "weighting": pl.DataFrame(weights)}
