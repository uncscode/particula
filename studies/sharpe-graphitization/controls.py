"""Check spatial support, energy alignment and pre-edge sensitivity.

The two protocols do not randomize field or dose. A footprint is defined
only by complete headers in the supplied archive for the same material.
"""

from itertools import product

import numpy as np
import polars as pl
from scans import hdrscan, registered, stacks
from scipy import ndimage as ndi


def coverage(source, sample, z, previous):
    """Fraction of stack pixels covered by an earlier archived map."""
    name, x, y, e, _ = z
    start, stop, dwell = hdrscan(source, name)
    covered = np.zeros((len(y), len(x)), dtype=bool)
    for _, when, u, v in previous:
        if when >= start:
            continue
        covered |= (
            (x[None, :] >= min(u))
            & (x[None, :] <= max(u))
            & (y[:, None] >= min(v))
            & (y[:, None] <= max(v))
        )
    return dict(
        sample=sample,
        scan=name,
        coverage=covered.mean(),
        planes=len(e),
        seconds=(stop - start).total_seconds(),
        dwell=dwell,
        step_x=np.diff(x).mean(),
        step_y=np.diff(y).mean(),
    )


def project(d, e):
    """Align only common channels. The fourth is a registration image."""
    idx = [np.argmin(abs(e - u)) for u in [278, 285.4, 320, 288.6]]
    ma, _, reg, bg, _ = registered(e[idx], d[idx])
    return ma, reg[:3], bg


def blank_od(reg, zone, mean=False):
    """Compute signed optical density using the selected blank area."""
    level = (np.nanmean if mean else np.nanmedian)(reg[:, zone], axis=1)
    clean = np.where(reg > 0, reg, np.nan)
    return -np.log(clean / level[:, None, None])


def sample_core(pair, m, t):
    """Test the ratio screen on a shared core, in stack coordinates."""
    x, y, ma, mr, mb = m
    u, v, ta, tr, tb = t
    mm = ma[pair["m_k"]][0]
    tm = ta[pair["s_k"]][0]
    cm, ct = [ndi.binary_erosion(mask, iterations=2) for mask in (mm, tm)]
    i, j = np.where(ct)
    di = (v[i] + pair["m_y"] - pair["s_y"] - y[0]) / np.diff(y).mean()
    dj = (u[j] + pair["m_x"] - pair["s_x"] - x[0]) / np.diff(x).mean()
    methods = [
        ("main", 0, 0),
        ("mean", 0, 0),
        ("local", 0, 0),
        ("smooth", 0, 0),
        ("smooth5", 0, 0),
    ]
    methods.extend(
        (f"shift_{a}_{b}", a, b)
        for a, b in product((-1, 0, 1), repeat=2)
        if a or b
    )
    for method, a, b in methods:
        aligned = np.rint(di).astype(int) + a, np.rint(dj).astype(int) + b
        assert all(
            np.all((k >= 0) & (k < n))
            for k, n in zip(aligned, mm.shape, strict=True)
        )
        keep = cm[aligned]
        earlier = tuple(k[keep] for k in aligned)
        later = i[keep], j[keep]

        def screen(reg, bg, mask, index, method=method):
            zone = ~bg
            if method == "local":
                zone &= ndi.binary_dilation(mask, iterations=13)
            pre, _, post = blank_od(reg, zone, method == "mean")
            ok = (pre > 0) & (pre <= 1.5) & (post > 0) & (post <= 1.5)
            contrast = pre - 0.5 * post
            if method.startswith("smooth"):
                size = 5 if method == "smooth5" else 3
                good = np.isfinite(contrast)
                contrast = ndi.uniform_filter(np.where(good, contrast, 0), size)
                ok &= ndi.minimum_filter(good, size)
            return ok[index], contrast[index] > 0

        valid0, a0 = screen(mr, mb, mm, earlier)
        valid1, a1 = screen(tr, tb, tm, later)
        ok = valid0 & valid1

        def count(mask, ok=ok):
            return int(np.sum(ok & mask))

        yield dict(
            sample=pair["sample"],
            scan=pair["s_scan"],
            k=pair["s_k"],
            method=method,
            common=int(keep.sum()),
            pixels=int(ok.sum()),
            m_above=count(a0),
            s_above=count(a1),
            rise=count(~a0 & a1),
            fall=count(a0 & ~a1),
        )


def full_signals(z, sample, covered):
    """Check if whole-stack results differ with map coverage across fields."""
    name, x, y, e, d = z
    ma, _, reg, _, level = registered(e, d)
    area = np.diff(x).mean() * np.diff(y).mean()
    relevant = (e <= 290) | (e >= 310)
    for k, (m, edge) in enumerate(ma):
        if edge:
            continue
        mask = ndi.binary_dilation(m, iterations=2)
        raw = reg[:, mask]
        valid = (raw > 0).all(axis=0)
        removed = int((~valid).sum())
        assert valid.any()
        od = -np.log(raw[:, valid] / level[:, None])
        a = od.sum(axis=1) * area

        def avg(lo, hi, a=a):
            nodes = np.r_[lo, e[(e > lo) & (e < hi)], hi]
            return np.trapezoid(np.interp(nodes, e, a), nodes) / (hi - lo)

        yield dict(
            sample=sample,
            scan=name,
            k=k,
            coverage=covered,
            pixels=valid.sum(),
            removed=removed,
            max_od=od[relevant].max(),
            pre=a[e <= 282].mean(),
            w=avg(284.5, 285.6),
            b=avg(310, 319),
            at_2886=np.interp(288.6, e, a),
            min_2886=min(np.interp(np.linspace(288.4, 288.8, 9), e, a)),
            max_2886=max(np.interp(np.linspace(288.4, 288.8, 9), e, a)),
        )


def check_fields(source, pairs):
    """Rebuild all same-core checks from the raw maps and stacks."""
    cores, coverage_rows, signals, blanks = [], [], [], []
    optical = []
    for sample in ("X1", "X2", "X4", "X5"):
        selected = pairs.filter(pl.col("sample") == sample).to_dicts()
        previous = []
        maps = {}
        for name, x, y, e, d in stacks(source, sample, "Maps"):
            previous.append((name, hdrscan(source, name)[1], x, y))
            if any(p["m_scan"] == name for p in selected):
                maps[name] = (x, y, *project(d, e))
                picked = [p["m_k"] for p in selected if p["m_scan"] == name]
                blanks.extend(blank_tiles(name, maps[name], picked))
                optical.extend(optical_stress(name, maps[name], picked))
        for z in stacks(source, sample):
            row = coverage(source, sample, z, previous)
            coverage_rows.append(row)
            signals.extend(full_signals(z, sample, row["coverage"]))
            name, x, y, e, d = z
            target = (x, y, *project(d, e))
            picked = [p["s_k"] for p in selected if p["s_scan"] == name]
            if picked:
                blanks.extend(blank_tiles(name, target, picked))
                optical.extend(optical_stress(name, target, picked))
            for p in selected:
                if p["s_scan"] == name:
                    cores.extend(sample_core(p, maps[p["m_scan"]], target))
    assert len(coverage_rows) == 17
    assert len(cores) == pairs.height * 13
    return {
        "coverage": pl.DataFrame(coverage_rows),
        "cores": pl.DataFrame(cores),
        "full": pl.DataFrame(signals),
        "blanks": pl.DataFrame(blanks),
        "optical": pl.DataFrame(optical),
    }


def blank_tiles(scan, projected, indices):
    """Compare aperture areas with residual OD in complete blank tiles."""
    x, y, ma, reg, bg = projected
    area = np.diff(x).mean() * np.diff(y).mean()
    od = blank_od(reg, ~bg)
    apertures = [ndi.binary_dilation(ma[k][0], iterations=2) for k in indices]
    for label, plane in zip(("pre", "near", "post"), od, strict=True):
        valid = np.isfinite(plane)
        total = sum(int(np.sum(valid & mask)) for mask in apertures) * area
        overlap = np.sum((np.sum(apertures, axis=0) > 1) & valid) * area
        for width in (8, 16):
            ny, nx = np.array(plane.shape) // width
            # Anchor nonoverlapping tiles at the first raster pixel.
            a = np.where(bg, np.nan, plane)[: ny * width, : nx * width]
            values = a.reshape(ny, width, nx, width).mean(axis=(1, 3))
            values = values[np.isfinite(values)]
            if len(values) == 0:
                continue
            yield dict(
                scan=scan,
                energy=label,
                width=width,
                tiles=len(values),
                area=total,
                overlap=overlap,
                mean=values.mean(),
                abs95=np.quantile(abs(values), 0.95),
                largest=abs(values).max(),
            )


def optical_stress(scan, projected, indices):
    """Alter transmission before logging. Keep the original particle list.

    Translate the fixed apertures by up to one pixel in each axis.
    Neither convolution nor pooling fills a missing observation in
    the final inventory. Missing neighbors carry zero weight.
    """
    x, y, ma, reg, bg = projected
    area = np.diff(x).mean() * np.diff(y).mean()
    apertures = []
    for amount in [0, 2, 4]:
        aperture = np.logical_or.reduce(
            [
                ma[k][0]
                if amount == 0
                else ndi.binary_dilation(ma[k][0], iterations=amount)
                for k in indices
            ]
        )
        coords = np.nonzero(aperture)
        apertures.append((amount, coords))

    for energy, img in zip(("pre", "near", "post"), reg, strict=True):
        good = img > 0
        v = np.where(good, img / np.nanmedian(img[~bg]), 0.0)
        for name, variants in _resample(v, good.astype(float)):
            for dilation, (i, j) in apertures:
                amounts = []
                for updated in variants:
                    for a, b in [
                        (0, 0),
                        *[
                            (u, w)
                            for u, w in product((-1, 0, 1), repeat=2)
                            if u or w
                        ],
                    ]:
                        yi, xi = i + a, j + b
                        inside = (
                            (yi >= 0)
                            & (xi >= 0)
                            & (yi < v.shape[0])
                            & (xi < v.shape[1])
                        )
                        ij = yi[inside], xi[inside]
                        amounts.append(
                            -area * np.log(updated[ij][good[ij]]).sum()
                        )
                yield dict(
                    scan=scan,
                    energy=energy,
                    method=name,
                    dilation=dilation,
                    center=amounts[0],
                    lower=min(amounts),
                    upper=max(amounts),
                )


def _resample(v, weights):
    """Test blurring and binning in transmission space."""
    yield "native", [v]
    for sigma in (1, 2):
        yield (
            f"gauss{sigma}",
            [
                ndi.gaussian_filter(v, sigma)
                / np.maximum(ndi.gaussian_filter(weights, sigma), 1e-12)
            ],
        )
    result = []
    for a, b in product((0, 1), repeat=2):

        def tile(z, a=a, b=b):
            h, w = z.shape
            padded = np.pad(z, ((a, (a + h) % 2), (b, (b + w) % 2)))
            return padded.reshape(
                padded.shape[0] // 2, 2, padded.shape[1] // 2, 2
            ).sum(axis=(1, 3))

        block = tile(v) / np.maximum(1, tile(weights))
        result.append(
            block.repeat(2, axis=0).repeat(2, axis=1)[
                a : a + v.shape[0], b : b + v.shape[1]
            ]
        )
    yield "block2", result
