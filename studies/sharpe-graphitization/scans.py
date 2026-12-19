"""Recover archived X-ray signals without using the heating data.

The three target energies for the paired comparisons are 278, 285.4 and
320 eV. The nearest plane to 288.6 eV is used for alignment and segmentation.
Coordinates are measured in micrometres. Header times have no stated zone.
"""

import re
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl
from scipy import ndimage as ndi
from scipy.signal import correlate


def stacks(s, sample, kind="Stacks"):
    """Read complete planes in header order and check the raster shape."""
    for hdr in sorted(
        k
        for k in s.namelist()
        if f"/{sample}/{kind}/" in k and k.endswith(".hdr")
    ):
        content = s.read(hdr).decode(errors="replace")
        axes = []
        for match in re.findall(r"Points\s*=\s*\(([^)]+)\)", content)[:3]:
            a = np.fromstring(match, sep=",")
            assert len(a) - 1 == a[0]
            axes.append(a[1:])
        x, y, e = axes
        keep = [
            i
            for i in range(e.size)
            if f"{hdr[:-4]}_a{i:03}.xim" in s.namelist()
        ]
        data = np.array(
            [
                np.loadtxt(BytesIO(s.read(f"{hdr[:-4]}_a{i:03}.xim")))
                for i in keep
            ]
        )
        e = e[keep]
        assert data.shape == (len(e), len(y), len(x))
        yield Path(hdr).stem, x, y, e, data


def signal(raw):
    """Return provisional absorption for locating structures."""
    # Only used for registration and segmentation, not quantification.
    return -np.log(np.maximum(raw, 1) / np.median(raw))


def shift(c):
    """Emphasize low-contrast edges for integer registration."""
    z = c - c.mean()
    return ndi.gaussian_filter(np.minimum(z, 0.4), 1.25)


def registers(data, e):
    """Locate the cross-correlation peak against the 288.6 eV plane."""
    ref = shift(signal(data[np.argmin(abs(e - 288.55))]))
    shifts = []
    for im in data:
        c = correlate(ref, shift(signal(im)), mode="full", method="fft")
        sh = (
            np.array(np.unravel_index(np.argmax(c), c.shape))
            - np.array(im.shape)
            + 1
        )
        shifts.append(sh)
    return np.array(shifts)


def masks(img, cut=0.15):
    """Identify connected components and flag clipped particles."""
    smoothed = ndi.gaussian_filter(img, 1)
    labs, n = ndi.label(smoothed > cut)
    masks = []
    for k in range(1, n + 1):
        blob = labs == k
        y, x = np.where(blob)
        if len(x) < 25:
            continue
        edge = (
            x.min() == 0
            or y.min() == 0
            or x.max() == img.shape[1] - 1
            or y.max() == img.shape[0] - 1
        )
        masks.append((blob, edge))
    return masks


def registered(e, d, cut=0.15):
    """Return masks, registration shifts, images and background."""
    ref = signal(d[np.argmin(abs(e - 288.55))])
    ma = masks(ref, cut)
    shifts = registers(d, e)
    reg = np.array(
        [
            ndi.shift(plane, h, order=0, cval=np.nan)
            for plane, h in zip(d, shifts, strict=True)
        ]
    )
    bg = ndi.binary_dilation(ndi.gaussian_filter(ref, 1) > 0.08, iterations=4)
    bglev = np.nanmedian(reg[:, ~bg], axis=1)
    return ma, shifts, reg, bg, bglev


def hdrscan(s, name):
    """Read scan times and dwell without assuming a time zone."""
    k = next(k for k in s.namelist() if k.endswith("/" + name + ".hdr"))
    txt = s.read(k).decode(errors="replace")
    h = re.findall('Image(\\d+)_0 = .*?Time = "([^"]+)"', txt)
    hours = [datetime.strptime(t, "%Y %b %d %H:%M:%S") for _, t in h]
    dwell = re.search("Dwell = ([0-9.]+);", txt)[1]
    return hours[0], hours[-1], float(dwell)


def record(s, z):
    """Calculate size, location and signed OD integrals for each mask."""
    scan, x, y, e, d = z
    start, stop, dwell = hdrscan(s, scan)
    ids = [abs(e - u).argmin() for u in [278, 285.4, 288.6, 320]]
    assert max(abs(e[ids] - np.array([278, 285.4, 288.6, 320]))) < 0.06
    ma, sh, reg, bg, bglev = registered(e[ids], d[ids])
    a = np.diff(x).mean() * np.diff(y).mean()
    rows = []
    for k, (m, edge) in enumerate(ma):
        iy, ix = np.where(m)
        ap = ndi.binary_dilation(m, iterations=2)
        raw = reg[:, ap]
        od = -np.log(np.maximum(raw, 1) / bglev[:, None])
        sums = np.nansum(od, axis=1) * a
        rows.append(
            dict(
                scan=scan,
                k=k,
                x=x[ix].mean(),
                y=y[iy].mean(),
                diam=np.sqrt(4 * m.sum() * a / np.pi),
                edge=edge,
                zero=(raw <= 0).any(),
                missing=np.isnan(raw).sum(),
                max_od=np.nanmax(od[[0, 1, 3]]),
                start=start,
                stop=stop,
                dwell=dwell,
                pre=sums[0],
                near=sums[1],
                cooh=sums[2],
                post=sums[3],
            )
        )
    return rows


def match(c, t):
    """Screen candidate pairs by chronology, geometry and dwell."""
    return (
        c["start"].date() == t["start"].date()
        and c["stop"] < t["start"]
        and c["dwell"] == t["dwell"] == 1
        and not (c["edge"] or t["edge"])
        and np.hypot(c["x"] - t["x"], c["y"] - t["y"]) <= 0.25
        and 0.75 <= c["diam"] / t["diam"] <= 1.33
    )


def matches(s, sample, inventory):
    """Require an unambiguous match in both directions."""
    print("running", sample, flush=True)
    coll = []
    for kind in ["Maps", "Stacks"]:
        q = []
        for z in stacks(s, sample, kind):
            r = record(s, z)
            inventory.append(
                dict(
                    sample=sample,
                    scan=z[0],
                    kind=kind,
                    planes=len(z[3]),
                    components=len(r),
                    complete=sum(not item["edge"] for item in r),
                )
            )
            q.extend(r)
        coll.append(q)
    maps, stacks0 = coll
    pairs = [(m, t) for m in maps for t in stacks0 if match(m, t)]
    matched = []
    for m, t in pairs:
        if (
            any((k == m and v != t) or (k != m and v == t) for k, v in pairs)
            or m["zero"]
            or t["zero"]
        ):
            continue
        matched.append(
            {
                "sample": sample,
                **{"m_" + k: v for k, v in m.items()},
                **{"s_" + k: v for k, v in t.items()},
            }
        )
    return matched


def variants(z, selected):
    """Vary aperture, blank, alignment and the classification screen."""
    scan, x, y, e, d = z
    ids = [abs(e - u).argmin() for u in [278, 285.4, 288.6, 320]]
    ma, _, reg, bg, _ = registered(e[ids], d[ids])
    area = np.diff(x).mean() * np.diff(y).mean()
    rows = []
    for k in selected:
        m = ma[k][0]
        core = ndi.binary_erosion(m, iterations=2)
        local = ndi.binary_dilation(m, iterations=13) & ~bg
        for method in (
            "main",
            "mask",
            "d4",
            "d6",
            "local",
            "mean",
            "local_mean",
            "common",
            "unaligned",
            "erode",
            "tight",
            "wide",
            "dark5",
            "dark10",
        ):
            zone = local if method.startswith("local") else ~bg
            lev = (np.nanmean if method.endswith("mean") else np.nanmedian)(
                reg[:, zone], axis=1
            )
            q = {"mask": 0, "d4": 4, "d6": 6, "erode": -2}.get(method, 2)
            ap = (
                ndi.binary_dilation(m, iterations=q)
                if q > 0
                else m
                if q == 0
                else core
            )
            if method == "common":
                ap &= np.isfinite(reg).all(axis=0)
            if method in ("tight", "wide"):
                mm = masks(
                    signal(d[ids[2]]), 0.25 if method == "tight" else 0.1
                )
                best = max(mm, key=lambda t: np.sum(m & t[0]))[0]
                ap = ndi.binary_dilation(best, iterations=2)
            raw = reg if method != "unaligned" else d[ids]
            dark = {"dark5": 5, "dark10": 10}.get(method, 0)
            # Stress dark offsets without clipping retained signals.
            used = raw[[0, 1, 3]]
            assert np.nanmin(used[:, ap]) > dark

            def od(mask, used=used, dark=dark, lev=lev):
                return -np.log(
                    (used[:, mask] - dark) / (lev[[0, 1, 3], None] - dark)
                )

            sums = np.nansum(od(ap), axis=1) * area
            p, _, b = od(core)
            ok = (b > 0) & (b <= 1.5) & (p <= 1.5) & (p > 0)
            rows.append(
                dict(
                    scan=scan,
                    k=k,
                    method=method,
                    pre=sums[0],
                    near=sums[1],
                    post=sums[2],
                    pixels=int(ok.sum()),
                    above=int((p[ok] > 0.5 * b[ok]).sum()),
                )
            )
    return rows


def whole_stack(z):
    """Unheated X2 challenge. Use only acquired planes, before any spline."""
    scan, x, y, e, d = z
    ma, _, reg, bg, level = registered(e, d)
    target = ((e >= 284) & (e <= 285.7)) | (e >= 310) | (e <= 282)
    spectra = []
    for k, (mask, edge) in enumerate(ma):
        if edge:
            continue
        for method in ("main", "mask", "local", "common"):
            ap = (
                mask
                if method == "mask"
                else ndi.binary_dilation(mask, iterations=2)
            )
            if method == "common":
                ap &= np.isfinite(reg).all(axis=0)
            if method == "local":
                zone = ndi.binary_dilation(mask, iterations=13) & ~bg
                blank = np.nanmedian(reg[:, zone], axis=1)
            else:
                blank = level
            raw = reg[:, ap]
            assert np.nanmin(raw) > 0
            od = -np.log(raw / blank[:, None])
            sig = np.nanmean(od, axis=1)
            pre = sig[e <= 282].mean()

            def avg(lo, hi, sig=sig):
                nodes = np.r_[lo, e[(e > lo) & (e < hi)], hi]
                return np.trapezoid(np.interp(nodes, e, sig), nodes) / (hi - lo)

            spectra.append(
                dict(
                    scan=scan,
                    k=k,
                    method=method,
                    pre=pre,
                    w=avg(284.5, 285.6),
                    b=avg(310, 319),
                    max_od=np.nanmax(od[target]),
                    missing=int(np.isnan(raw).sum()),
                    pixels=ap.sum(),
                )
            )
    return spectra


def reduce_scans(source):
    """Match by header position and size before inspecting paired ratios."""
    inventory = []
    pairs = []
    tests = []
    prior = []
    for sample in ("X2", "X1", "X4", "X5"):
        matches_here = matches(source, sample, inventory)
        pairs.extend(matches_here)
        for kind, prefix in (("Maps", "m_"), ("Stacks", "s_")):
            for z in stacks(source, sample, kind):
                if sample == "X2" and kind == "Stacks":
                    prior.extend(whole_stack(z))
                selected = [
                    pair[prefix + "k"]
                    for pair in matches_here
                    if pair[prefix + "scan"] == z[0]
                ]
                if selected:
                    tests.extend(variants(z, selected))
    assert len(pairs) == 19 and len(prior) == 44 and len(tests) == 19 * 2 * 14
    return {
        "inventory": pl.DataFrame(inventory),
        "pairs": pl.DataFrame(pairs),
        "variants": pl.DataFrame(tests),
        "prior": pl.DataFrame(prior),
    }
