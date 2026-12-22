"""Reconstruct spectral screens in six selected Richland fields.

Inputs are counts from Cheng et al., Zenodo 13798865. Each field is one
scan, each mask island is a connected region, and neither is an independent
fire. The alternative screens do not implement Sharpe's Soot Index.
"""

from pathlib import Path

import numpy as np
import polars as pl
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.signal import correlate

FIELDS = (
    "180826021",
    "180826024",
    "180826028",
    "190309093",
    "190309111",
    "190309113",
)
# Channel set for the mask, primary test, adjacent test and local curvature.
ENERGIES = np.array(
    [
        278,
        278.5,
        279,
        280,
        281,
        282,
        285.1,
        285.25,
        285.4,
        285.55,
        285.7,
        288.55,
        291.1,
        292,
        292.5,
        293,
        293.5,
        294,
        294.5,
        295,
        295.5,
        301.125,
        303,
        306.778,
        308.667,
        312.445,
        314.334,
        316.223,
        318.112,
        320.001,
    ]
)
# Rounded digitized HOPG ratio at 285.4 eV. Also test the peak calibration.
CUTOFF = 0.35 * 2.343
NEIGHBOURS = np.ones((3, 3), bool)


def registration(reference, moving):
    """Return dy, dx in pixels via smoothed log-image correlation."""
    a, b = [ndi.gaussian_filter(-np.log(y), 1) for y in (reference, moving)]
    a -= a.mean()
    b -= b.mean()
    c = correlate(a, b, mode="same")
    peak = (
        np.array(np.unravel_index(c.argmax(), c.shape)) - np.array(c.shape) // 2
    )
    r = max(3, int(np.ceil(abs(peak).max())) + 2)
    inner = np.s_[r:-r, r:-r]
    u = a[inner].ravel()
    if len(u) < 100:
        raise ValueError("Insufficient common area")

    def objective(d):
        v = ndi.shift(b, d, order=1, mode="nearest")[inner].ravel()
        v -= v.mean()
        return -np.dot(u, v) / np.linalg.norm(v)

    opt = minimize(
        objective,
        peak.astype(float),
        method="Nelder-Mead",
        options={
            "initial_simplex": peak + np.array([[0, 0], [0.25, 0], [0, 0.25]]),
            "xatol": 0.001,
        },
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def load_field(folder, key):
    """Read 111-energy exports and selected frames. Check the header grid."""
    import re

    prefix = f"532_{key}_"
    files = sorted(folder.glob(prefix + "STACKLab_*.txt"))
    spectra = np.stack([np.loadtxt(f) for f in files])
    x = spectra[0, :, 0]
    hdr = (folder / f"{prefix}532_{key}.hdr").read_text(encoding="latin1")
    points = re.search(r"StackAxis.*?Points\s*=\s*\(111,([^)]*)", hdr, re.S)
    if not points or not np.allclose(
        x, np.fromstring(points[1], sep=","), atol=0.001
    ):
        raise ValueError("Grid mismatch")
    if not ((spectra[:, :, 0] == x).all() and np.all(np.diff(x) > 0)):
        raise ValueError("Ambiguous energy grid")
    ix = [np.argmin(abs(x - v)) for v in ENERGIES]
    if not np.allclose(x[ix], ENERGIES, atol=0.001):
        raise ValueError("Missing energy")
    cube = np.stack(
        [np.loadtxt(folder / f"{prefix}532_{key}_a{k:03}.xim") for k in ix]
    )
    if not np.all(np.isfinite(cube) & (cube > 0)):
        raise ValueError("Bad counts")
    pitch = float(re.search(r"XStep = ([.0-9]+)", hdr)[1])
    if pitch != float(re.search(r"YStep = ([.0-9]+)", hdr)[1]):
        raise ValueError("Non-square pixels")
    spec = pl.DataFrame(
        {
            "field": key,
            "roi": [int(f.stem.split("_")[-1]) for f in files],
            **{f"od_{v:g}": spectra[:, k, 1] for k, v in enumerate(x)},
        }
    )
    return cube, spec, pitch * 1000


def align(cube):
    """Register each frame to 293.5 eV and resample counts once."""
    ref = cube[list(ENERGIES).index(293.5)]
    shifts = np.array([registration(ref, frame) for frame in cube])
    images = np.stack(
        [
            ndi.shift(frame, d, order=1, mode="constant", cval=np.nan)
            for frame, d in zip(cube, shifts, strict=True)
        ]
    )
    return images, shifts


def connected(mask, minimum):
    """Label islands after an area cut, conserving diagonal connections."""
    labels, _ = ndi.label(mask, NEIGHBOURS)
    keep = np.bincount(labels.ravel())[labels] >= minimum
    return ndi.label(keep & mask, NEIGHBOURS)[0]


def segment(images, minimum_od=0.22, minimum_pixels=15):
    """Use only continuum bands for feature selection and blank locations."""
    good = np.isfinite(images).all(axis=0)
    a = np.where(good, images, np.nanmedian(images, axis=(1, 2))[:, None, None])
    choose = (ENERGIES >= 292) & (ENERGIES <= 295.5)
    mean = a[choose].mean(0)
    smooth = ndi.gaussian_filter(np.log(np.median(mean) / mean), 0.7)
    bg = (smooth < 0.05) & good
    if bg.sum() < 100:
        raise ValueError("Too few blank pixels")
    od = np.log(np.median(a[:, bg], axis=1)[:, None, None] / a)
    support = od[choose].mean(0)
    sel = (support > minimum_od) & ndi.binary_erosion(good, iterations=2)
    return connected(sel, minimum_pixels), od, bg, support


def gates(data, labels, cut=CUTOFF):
    """Apply pixel and region screens. Pool OD before forming a ratio."""
    v = dict(zip(ENERGIES, data, strict=True))
    tc = v[320.001] - v[278]
    aromatic = v[285.4] - v[278]
    tc2 = v[318.112] - v[278.5]
    alt = (v[285.25] + v[285.55]) / 2 - v[278.5]
    mask = labels > 0
    pixel = mask & (tc > 0) & (aromatic >= cut * tc)
    near = mask & (tc2 > 0) & (alt >= cut * tc2)

    def total(a):
        return np.bincount(labels.ravel(), a.ravel())[labels]

    region = mask & (total(tc) > 0) & (total(aromatic) >= cut * total(tc))
    inner = ndi.binary_erosion(mask, NEIGHBOURS)
    return (
        {
            "all": mask,
            "pixel": pixel,
            "other": mask & ~pixel,
            "near": near,
            "both": pixel & near,
            "cluster": connected(pixel & near, 4) > 0,
            "region": region,
            "rim": mask & ~inner,
            "inner": inner,
            "high_jump": pixel & (tc > 0.25),
        },
        tc,
        aromatic,
    )


def summarize(key, od, labels, support):
    """Retain raw sums to prevent silent changes of weights on pooling."""
    masks, jump, arom = gates(od, labels)
    v = dict(zip(ENERGIES, od, strict=True))
    height = v[306.778] - 0.6 * v[303] - 0.4 * v[312.445]
    denom = v[306.778] - (v[280] + v[281] + v[282]) / 3
    rows = []
    for name, sel in masks.items():
        rows.append(
            dict(
                field=key,
                gate=name,
                n=int(sel.sum()),
                n_pixel=int((sel & masks["pixel"]).sum()),
                regions=len(np.unique(labels[sel])),
                jump=jump[sel].sum(),
                aromatic=arom[sel].sum(),
                continuum=support[sel].sum(),
                excess=height[sel].sum(),
                base=denom[sel].sum(),
            )
        )
    return rows


def noise_null(od, labels, bg, support, offset, *, seed=308, draws=128):
    """Uniform spectrum, measured thickness proxy and blank noise.

    This tests marginal crossing rates. Resampling vectors preserves their
    cross-energy covariance, but destroys spatial dependence. No simulated
    cluster size or confidence interval follows from this null.
    """
    mask = labels > 0
    rim = mask & ~ndi.binary_erosion(mask, NEIGHBOURS)
    bands = [278, 285.4, 320.001, 278.5, 285.25, 285.55, 318.112]
    q = od[[list(ENERGIES).index(e) for e in bands]]
    beta = q[:, mask].sum(1) / support[mask].sum()
    target = beta[:, None, None] * support[None, :, :]
    for n in [1, 4, 5]:
        target[n] = ndi.shift(target[n], offset, order=1, mode="nearest")
    truth = target[:, mask]
    residual = q[:, bg]
    residual -= np.mean(residual, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    totals = np.zeros(4, dtype=int)
    for start in range(0, draws, 16):
        size = min(16, draws - start)
        e = residual[
            :, rng.integers(residual.shape[1], size=(size, mask.sum()))
        ]
        # Approximate count-limited OD noise grows as 1/sqrt(transmission).
        a, b, c, u, v, w, z = (
            truth[:, None, :] + np.exp(0.5 * truth[:, None, :]) * e
        )
        flag = (b - a >= CUTOFF * (c - a)) & (c > a)
        nearby = ((v + w) / 2 - u >= CUTOFF * (z - u)) & (z > u)
        totals += [
            flag.sum(),
            flag[:, rim[mask]].sum(),
            flag[:, ~rim[mask]].sum(),
            (flag & nearby).sum(),
        ]
    return totals / (
        draws
        * np.array([mask.sum(), rim.sum(), (mask & ~rim).sum(), mask.sum()])
    )


def sensitivity(od, labels, support, key, case):
    """Compare masks, reference calibration, and smoothing."""
    masks, jump, arom = gates(
        od, labels, cut=0.35 * 2.771 if case == "peak" else CUTOFF
    )
    a, p, r = masks["all"], masks["pixel"], masks["region"]
    return dict(
        field=key,
        case=case,
        pixels=int(a.sum()),
        regions=labels.max(),
        pixel_n=int(p.sum()),
        near_both=int(masks["both"].sum()),
        region_n=len(np.unique(labels[r])),
        pixel_tc=jump[p].sum() / jump[a].sum(),
        region_tc=jump[r].sum() / jump[a].sum(),
        pixel_continuum=support[p].sum() / support[a].sum(),
        region_continuum=support[r].sum() / support[a].sum(),
        pooled=arom[a].sum() / jump[a].sum(),
    )


def analyze(source, out, keys=FIELDS):
    """Export study tables. One line of evidence per field and gate."""
    tables = {
        k: [] for k in ("gates", "noise", "variants", "alignment", "islands")
    }
    spectra = []
    for key in keys:
        cube, spec, pitch = load_field(source, key)
        spectra.append(spec)
        images, d = align(cube)
        lab, od, bg, s = segment(images)
        tables["gates"] += summarize(key, od, lab, s)
        for v, shift, frame in zip(ENERGIES, d, od, strict=True):
            tables["alignment"].append(
                dict(
                    field=key,
                    ev=v,
                    dy=shift[0],
                    dx=shift[1],
                    pitch_nm=pitch,
                    blank_sd=frame[bg].std(),
                )
            )
        masks, jump, arom = gates(od, lab)
        for i in range(1, lab.max() + 1):
            sel = lab == i
            yy, xx = np.nonzero(sel)
            tables["islands"].append(
                dict(
                    field=key,
                    island=i,
                    n=sel.sum(),
                    x=xx.mean(),
                    y=yy.mean(),
                    flags=masks["pixel"][sel].sum(),
                    adjacent=masks["both"][sel].sum(),
                    **{
                        f"od_{v:g}": a[sel].mean()
                        for v, a in zip(ENERGIES, od, strict=True)
                    },
                )
            )
        for r in [0.0, 0.5, 1.0]:
            offsets = [(0, 0)] if r == 0 else [(r, 0), (-r, 0), (0, r), (0, -r)]
            for dy, dx in offsets:
                rates = noise_null(od, lab, bg, s, (dy, dx))
                tables["noise"].append(
                    dict(
                        field=key,
                        offset=r,
                        dy=dy,
                        dx=dx,
                        rate=rates[0],
                        rim=rates[1],
                        inner=rates[2],
                        both=rates[3],
                    )
                )
        for name in ["base", "peak", "narrow", "wide", "smooth", "large"]:
            threshold = {"narrow": 0.32, "wide": 0.15}.get(name, 0.22)
            labels, alt, _, support = segment(
                images, threshold, 30 if name == "large" else 15
            )
            if name == "smooth":
                alt = ndi.gaussian_filter(alt, (0, 0.7, 0.7))
            tables["variants"].append(
                sensitivity(alt, labels, support, key, name)
            )
        print(key, cube.shape, pitch, "nm,", lab.max(), "regions")
    for name, rows in tables.items():
        pl.DataFrame(rows).write_csv(out / f"{name}.csv")
    pl.concat(spectra).sort("field", "roi").write_csv(out / "stacklab.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-date", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    analyze(args.source, args.output, FIELDS[:3] if args.first_date else FIELDS)
