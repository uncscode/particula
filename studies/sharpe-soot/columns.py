"""Cross-check two thickness products and align separately measured O frames.

Run on the local output of archive.py. Particles thickness in cm, Snew
thickness in µm and their associated mass units (g and fg) are interpretations
checked against pitch, mass, and dimensionless volume fractions in each file.
They are not independent physical calibrations.
"""

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from archive import PAIRS, PROCESSED
from scipy import ndimage as ndi
from scipy import signal
from scipy.optimize import minimize


def header(source, key):
    """Get scan centre, grid, pitch and channel energies in file order."""
    prefix = f"532_190309{key}"
    txt = (source / f"{prefix}_{prefix}.hdr").read_text(encoding="latin1")

    def number(k):
        return float(re.search(rf"\b{k} = ([-.0-9]+)", txt)[1])

    terms = "CentreXPos CentreYPos XPoints YPoints XStep YStep".split()
    grid = tuple(number(k) for k in terms)
    ev = re.search(r"StackAxis.*?Points\s*=\s*\(\d+,([^)]*)", txt, re.S)
    return grid, np.fromstring(ev[1], sep=",")


def counts(source, key, i):
    """Vertical orientation relative to Snew, confirmed at 320 eV."""
    stem = f"532_190309{key}"
    image = np.loadtxt(source / f"{stem}_{stem}_a{i:03}.xim")
    if not np.all(np.isfinite(image) & (image > 0)):
        raise ValueError("Invalid counts")
    return image[::-1]


def string(dataset):
    """Decode the MATLAB character vector."""
    return "".join(map(chr, dataset[()].ravel()))


def inventory(f, key, pitch):
    """Verify the mask ordering and return maps in row, column order."""
    p, s = f["Particles"], f["Snew"]
    mask = p["partmask"][()].transpose(0, 2, 1) > 0
    occupied = mask.any(0)
    if mask.sum(0).max() != 1:
        raise ValueError("Overlapping particle masks")
    np.testing.assert_allclose(
        p["area"][()].ravel(), mask.sum((1, 2)) * (pitch * 1e-7) ** 2
    )
    org, soot = [
        p[f"part{k}T"][()].transpose(0, 2, 1) * 1e7 for k in ("org", "soot")
    ]
    flagged = soot.sum(0) > 0
    binary = [f[q][()].T > 0 for q in s["BinCompMap"][()].ravel()]
    np.testing.assert_array_equal(binary[2], flagged)
    if (
        not np.all(binary[0][flagged])
        or np.any(org[soot > 0])
        or np.any(soot < 0)
    ):
        raise ValueError("Unexpected organic and soot overlap")
    np.testing.assert_array_equal(p["partinorgM"][()], 0)
    for a, typ, rho in [(org, "org", 1.3), (soot, "soot", 2.0)]:
        np.testing.assert_array_equal(a[~mask], 0)
        mass = a.sum((1, 2)) * pitch**2 * 1e-21 * rho
        np.testing.assert_allclose(
            mass, p[f"part{typ}M"][()].ravel(), atol=1e-29
        )
    np.testing.assert_allclose(
        p["TotalM"][()], p["partorgM"][()] + p["partsootM"][()]
    )
    np.testing.assert_allclose(
        p["CompMfracSoot"][()].ravel(),
        p["partsootM"][()].ravel() / p["TotalM"][()].ravel(),
    )

    # Xvalue and Yvalue describe the cropped image extents, in micrometres.
    area = s["Xvalue"][()].item() * s["Yvalue"][()].item() / occupied.size
    tm = s["ThickMap"][()][:3].transpose(0, 2, 1)
    if (
        not np.isfinite(tm[:2, occupied]).all()
        or not np.isfinite(tm[2, flagged]).all()
    ):
        raise ValueError("Missing thickness on a required ray")
    if np.any(tm[:, occupied] < 0) or np.any(tm[2, ~flagged] > 0):
        raise ValueError("Unexpected Snew allocation")
    for t, typ, rho in zip(
        tm, ("org", "inorg", "soot"), (1.9, 2.66, 1.8), strict=True
    ):
        mass = s["MassMap/" + typ][()].T
        np.testing.assert_allclose(
            (t * area * 1e3 * rho)[occupied], mass[occupied], atol=1e-12
        )
    # Outside the EC mask only, missing soot contributes zero to the sum.
    volume = np.stack([np.nansum(tm[:, m], axis=1) for m in mask]) * area * 1e9
    np.testing.assert_allclose(
        volume[:, 0] / volume.sum(1), s["VolFrac"][()].ravel()
    )
    label = [string(f[r]) for r in s["PartLabel"][()].ravel()]
    if (
        string(s["OVFassumedorg"]) != "oxalic"
        or string(s["OVFassumedinorg"]) != "K2SO4"
    ):
        raise ValueError("Unexpected reference material")
    rows = []
    for i, m in enumerate(mask):
        if label[i] != ("OCEC" if flagged[m].any() else "OC"):
            raise ValueError("Inconsistent label")
        rows.append(
            dict(
                field=int(key),
                particle=i + 1,
                label=label[i],
                rays=m.sum(),
                tagged=flagged[m].sum(),
                pitch_nm=pitch,
                area_b_nm2=area * 1e6,
                a_org_nm3=org[i].sum() * pitch**2,
                a_soot_nm3=soot[i].sum() * pitch**2,
                clipped_nm3=-np.minimum(org[i], 0).sum() * pitch**2,
                b_org_nm3=volume[i, 0],
                b_salt_nm3=volume[i, 1],
                b_soot_nm3=volume[i, 2],
                b_missing=np.isnan(tm[2, m]).sum(),
            )
        )
    return (
        rows,
        mask,
        org.sum(0),
        soot.sum(0),
        np.where(occupied, np.nan_to_num(tm), 0) * 1000,
    )


def align(ref, frame):
    """Maximize correlation of smoothed OD and negative log counts."""
    a, b = [ndi.gaussian_filter(q, 1) for q in (ref, -np.log(frame))]
    a -= a.mean()
    b -= b.mean()
    c = signal.correlate(a, b)
    i, j = np.array(b.shape) - 1
    y, x = np.indices(c.shape)
    c[~((abs(y - i) <= 12) & (abs(x - j) <= 12))] = 0
    r = np.array(np.unravel_index(c.argmax(), c.shape)) - [i, j]

    def objective(d):
        t = ndi.shift(b, d, order=1, mode="constant", cval=np.nan)[
            : a.shape[0], : a.shape[1]
        ]
        ok = np.isfinite(t)
        return -np.corrcoef(a[ok], t[ok])[0, 1]

    z = minimize(
        objective,
        r.astype(float),
        method="Nelder-Mead",
        options={
            "initial_simplex": r + np.array([[0, 0], [0.3, 0], [0, 0.3]]),
            "xatol": 0.002,
        },
    )
    if not z.success:
        raise ValueError("Registration did not converge")
    return np.round(z.x, 3), round(-z.fun, 4)


def oxygen(raw, shifts, mask, common=(0, 0), post=(0, 0), dilation=3):
    """Align photon counts before averaging optical depths at each edge."""
    ny, nx = mask.shape
    aligned = np.stack(
        [
            ndi.shift(
                frame,
                shift + common + (np.array(post) if j >= 3 else 0),
                order=1,
                mode="constant",
                cval=np.nan,
            )[:ny, :nx]
            for j, (frame, shift) in enumerate(zip(raw, shifts, strict=True))
        ]
    )
    valid = np.isfinite(aligned).all(0) & (aligned > 0).all(0)
    bg = (~ndi.binary_dilation(mask, iterations=dilation)) & valid
    if bg.sum() < 100:
        raise ValueError("Insufficient blank area")
    od = np.log(
        np.median(aligned[:, bg], axis=1)[:, None, None]
        / np.where(valid, aligned, 1)
    )
    diff = od[3:] - od[:3].mean(0)
    return valid, bg, od, diff.mean(0)


def contrast(c, o, t, r):
    """Return the relative response or NaN if a denominator is nonpositive."""
    if min(c[t].sum(), c[r].sum(), o[r].sum()) <= 0:
        return np.nan
    return (o[t].sum() / c[t].sum()) / (o[r].sum() / c[r].sum())


def profile(key, c, mask, tag, raw, shifts, quality):
    """Frozen centre and common offsets, then post-only and blank controls."""
    carrier = mask[np.any(mask & tag, axis=(1, 2))].any(0)
    rest = carrier & ~tag
    steps = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    tests = (
        [("common", y, x) for y, x in steps]
        + [("post", y / 2, x / 2) for y, x in steps[1:]]
        + [("blank6", 0, 0)]
    )
    for test, y, x in tests:
        v, bg, od, o = oxygen(
            raw,
            shifts,
            mask.any(0),
            common=(y, x) if test == "common" else (0, 0),
            post=(y, x) if test == "post" else (0, 0),
            dilation=6 if test == "blank6" else 3,
        )
        t, r = tag & v, rest & v
        d = contrast(c, o, t, r)
        a, b = (od[3:] - od[:3].mean(0))[:, t].sum(1)
        valid = min(t.sum() / tag.sum(), r.sum() / rest.sum())
        yield dict(
            field=int(key),
            o_field=int(PAIRS[key]),
            test=test,
            dy=y,
            dx=x,
            tag_n=t.sum(),
            rest_n=r.sum(),
            tag_c=c[t].sum(),
            tag_o=o[t].sum(),
            rest_c=c[r].sum(),
            rest_o=o[r].sum(),
            post548=a,
            post550=b,
            d=d,
            minimum_corr=min(quality),
            span=np.ptp(shifts, axis=0).max(),
            min_coverage=valid,
            blank_sd=o[bg].std(),
            blank_mean=o[bg].mean(),
            uniform_coating=c[r].mean() / c[t].mean(),
            pre_relative=contrast(od[:3].mean(0), o, t, r),
            inner=contrast(c, o, ndi.binary_erosion(t, np.ones((3, 3))), r),
        )


def extract(source, out):
    """Write compact inventory, checks and maps for forward calculations."""
    out.mkdir(parents=True, exist_ok=True)
    rows, coords, scores, features = [], [], [], []
    for key in PROCESSED:
        grid, e = header(source, key)
        with h5py.File(source / f"F532_190309{key}.mat", "r") as f:
            y = f["Snew/spectr"][()].transpose(0, 2, 1)
            np.testing.assert_allclose(
                f["Snew/eVenergy"][()].ravel(), e, atol=0.001
            )
            records, mask, org, soot, tm = inventory(f, key, grid[-1] * 1000)
        rows.extend(records)
        c = y[-1] - y[0]
        tag = soot > 0
        if len(e) == 111:
            for i, m in enumerate(mask):
                for group, sel in [("tag", m & tag), ("other", m & ~tag)]:
                    if not sel.any():
                        continue
                    features.extend(
                        dict(
                            field=int(key),
                            particle=i + 1,
                            group=group,
                            n=sel.sum(),
                            ev=ev,
                            od_sum=value,
                        )
                        for ev, value in zip(e, y[:, sel].sum(1), strict=True)
                    )
        if key == "093":
            # Largest tagged volume with both oxygen and a full scan.
            m = mask[6]
            yy, xx = np.nonzero(m)
            pl.DataFrame(
                dict(
                    x=xx - xx.min(),
                    y=yy - yy.min(),
                    jump=c[m],
                    a_org=org[m],
                    a_soot=soot[m],
                    b_org=tm[0, m],
                    b_salt=tm[1, m],
                    b_soot=tm[2, m],
                )
            ).write_csv(out / "depth.csv")
        if key not in PAIRS:
            continue
        ok = PAIRS[key]
        ogrid, oe = header(source, ok)
        np.testing.assert_array_equal(grid, ogrid)
        np.testing.assert_array_equal(oe, [524, 526, 528, 548, 550])
        raw = np.stack([counts(source, ok, j) for j in range(5)])
        for j, frame in enumerate([counts(source, key, len(e) - 1), *raw]):
            shift, corr = align(y[-1], frame)
            coords.append(
                dict(
                    field=int(key),
                    ev=([e[-1], *oe])[j],
                    dy=shift[0],
                    dx=shift[1],
                    corr=corr,
                )
            )
        shifts = np.array([[r["dy"], r["dx"]] for r in coords[-5:]])
        quality = [r["corr"] for r in coords[-5:]]
        scores.extend(profile(key, c, mask, tag, raw, shifts, quality))
        # Intermediate for independent spatial controls, kept out of plot ZIP.
        np.savez_compressed(
            out / f"maps{key}.npz",
            c=c,
            org=org,
            soot=soot,
            b=tm,
            labels=np.einsum("ijk,i->jk", mask, np.arange(1, len(mask) + 1)),
            raw=raw,
            shifts=shifts,
        )
    for name, table in [
        ("inventory", rows),
        ("transforms", coords),
        ("oxygen", scores),
        ("bands", features),
    ]:
        pl.DataFrame(table).write_csv(out / f"{name}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.source, args.out)
